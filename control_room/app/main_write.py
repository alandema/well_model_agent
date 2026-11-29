"""Internal service that runs the FOWM model and appends sensor readings to SQLite.

Reads ``app/configs/simulation_config.json`` and runs one write cycle every
``data_write_freq`` seconds of real time. Each write window simulates
``model_simulated_time`` seconds and emits ``model_simulated_points`` rows,
spaced evenly across that window. The simulated clock resumes from the latest
stored timestamp, or starts at the current UTC time if the database is empty.
The channels and units written are defined in
``app/configs/sensor_mappings.json``; each cell is stored as
``"<value> <unit>"``.
"""

import datetime
import json
import math
import os
import sqlite3
import time

import numpy as np

from well_models.fowm_model import load_initial_state, load_params, run_fowm_step

CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "configs", "simulation_config.json"
)
SENSOR_MAPPINGS_PATH = os.path.join(
    os.path.dirname(__file__), "configs", "sensor_mappings.json"
)
# Control-room root; relative db_path values are resolved against it.
CONTROL_ROOM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(SENSOR_MAPPINGS_PATH, "r", encoding="utf-8") as f:
    _SENSOR_MAPPINGS = json.load(f)

_STATE_COLUMNS = tuple(f"x{i}" for i in range(1, 7))


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class ReservoirPressureNoise:
    """Sample positive pressure disturbances with a fixed five-step correlation."""

    CORRELATION_LENGTH_STEPS = 5.0

    def __init__(self, intensity: float) -> None:
        intensity = float(intensity)
        if not math.isfinite(intensity) or intensity < 0:
            raise ValueError("reservoir pressure noise intensity must be >= 0")

        # For a lognormal multiplier, this maps the configured coefficient of
        # variation to its log-space standard deviation. The -sigma^2/2 offset
        # below keeps the expected pressure equal to its nominal value.
        log_variance = math.log1p(intensity**2)
        if not math.isfinite(log_variance):
            raise ValueError("reservoir pressure noise intensity is too large")
        self.log_std = math.sqrt(log_variance)
        self.rng = np.random.default_rng()
        self.log_deviation = self.log_std * self.rng.standard_normal()
        decay = math.exp(-1.0 / self.CORRELATION_LENGTH_STEPS)
        self.innovation_std = self.log_std * math.sqrt(
            -math.expm1(-2.0 / self.CORRELATION_LENGTH_STEPS)
        )
        self.decay = decay

    def apply(self, params: dict) -> None:
        """Set one held pressure sample and advance the exact OU process."""
        inputs = params["input_values"]
        nominal_pressure = float(inputs["reservoir_pressure"])
        if not math.isfinite(nominal_pressure) or nominal_pressure <= 0:
            raise ValueError("nominal reservoir_pressure must be positive and finite")

        inputs["reservoir_pressure"] = nominal_pressure * math.exp(
            self.log_deviation - 0.5 * self.log_std**2
        )

        self.log_deviation = (
            self.decay * self.log_deviation
            + self.innovation_std * self.rng.standard_normal()
        )


def append_reading(
    conn: sqlite3.Connection,
    timestamp: str,
    values: dict,
    input_values: dict,
    state: np.ndarray,
) -> None:
    """Append a sensor reading and its corresponding six-state model point.

    ``values`` holds the model outputs and ``input_values`` the model inputs.
    Each mapped channel is stored as ``"<value> <unit>"``, using the channel
    and unit from configs/sensor_mappings.json. The state is stored as numeric
    ``x1`` through ``x6`` values in ``state_points`` under the same timestamp.
    """
    merged = {**values, **input_values}
    columns = []
    row = []
    for name, entry in _SENSOR_MAPPINGS.items():
        columns.append(entry["channel"])
        value = merged.get(name)
        row.append(None if value is None else f"{value} {entry['unit']}")

    placeholders = ", ".join("?" for _ in range(len(columns) + 1))
    state_placeholders = ", ".join("?" for _ in range(len(_STATE_COLUMNS) + 1))
    with conn:
        conn.execute(
            f"INSERT INTO sensor_readings (timestamp, {', '.join(columns)}) "
            f"VALUES ({placeholders})",
            [timestamp] + row,
        )
        conn.execute(
            f"INSERT INTO state_points (timestamp, {', '.join(_STATE_COLUMNS)}) "
            f"VALUES ({state_placeholders})",
            [timestamp, *(float(value) for value in state)],
        )


def ensure_state_table(conn: sqlite3.Connection) -> None:
    """Create the state table for new databases and databases from older versions."""
    columns = ", ".join(f"{name} REAL NOT NULL" for name in _STATE_COLUMNS)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS state_points ("
        f"timestamp TEXT PRIMARY KEY, {columns})"
    )
    conn.commit()


def load_last_state(conn: sqlite3.Connection, initial_state) -> np.ndarray:
    """Resume from the latest stored state, or use configured x0 if none exists."""
    row = conn.execute(
        f"SELECT {', '.join(_STATE_COLUMNS)} FROM state_points "
        "ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return np.asarray(initial_state, dtype=float)

    state = np.asarray(row, dtype=float)
    if state.shape != (len(_STATE_COLUMNS),) or not np.all(np.isfinite(state)):
        raise ValueError("Latest state_points row must contain six finite state values")
    return state


def load_last_timestamp(conn: sqlite3.Connection):
    """Resume the simulated clock from the newest sensor reading, if present."""
    row = conn.execute(
        "SELECT timestamp FROM sensor_readings ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None

    timestamp = datetime.datetime.fromisoformat(row[0])
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=datetime.timezone.utc)
    return timestamp.astimezone(datetime.timezone.utc)


def main() -> None:
    config = load_config()
    db_path = config["db_path"]
    if not os.path.isabs(db_path):
        db_path = os.path.join(CONTROL_ROOM_DIR, db_path)
    write_freq = float(config["data_write_freq"])
    sim_time = float(config["model_simulated_time"])
    points_per_window = config["model_simulated_points"]
    if not math.isfinite(write_freq) or write_freq <= 0:
        raise ValueError("data_write_freq must be a positive finite number")
    if not math.isfinite(sim_time) or sim_time <= 0:
        raise ValueError("model_simulated_time must be a positive finite number")
    if (
        isinstance(points_per_window, bool)
        or not isinstance(points_per_window, int)
        or points_per_window <= 0
    ):
        raise ValueError("model_simulated_points must be a positive integer")
    point_interval = sim_time / points_per_window

    if not os.path.exists(db_path):
        raise SystemExit(
            f"Database not found at {db_path}. Run scripts/db_prepare.py first."
        )

    conn = sqlite3.connect(db_path, timeout=5)
    conn.execute("PRAGMA busy_timeout = 5000")
    ensure_state_table(conn)

    print(
        f"[main_write] Writing to {db_path} every {write_freq}s, "
        f"simulating {sim_time}s in {points_per_window} points "
        f"({point_interval}s per point)",
        flush=True,
    )

    # x0 is only used at service start. Each point advances by one evenly
    # spaced interval and feeds its state into the next point for continuity.

    state = load_last_state(conn, load_initial_state())
    simulated_timestamp = load_last_timestamp(conn)
    if simulated_timestamp is None:
        simulated_timestamp = datetime.datetime.now(datetime.timezone.utc)
    print(f"[main_write] Resuming from state {state.tolist()}", flush=True)
    noise_config = config.get("reservoir_pressure_noise", {})
    pressure_noise = (
        ReservoirPressureNoise(noise_config["intensity"])
        if noise_config.get("enable", False)
        else None
    )
    while True:
        cycle_started = time.monotonic()
        params = load_params()
        nominal_reservoir_pressure = params["input_values"]["reservoir_pressure"]
        window_start_timestamp = simulated_timestamp
        for point_index in range(1, points_per_window + 1):
            if pressure_noise is not None:
                params["input_values"]["reservoir_pressure"] = (
                    nominal_reservoir_pressure
                )
                pressure_noise.apply(params)
            state, values, input_values = run_fowm_step(
                state, point_interval, params
            )
            simulated_timestamp = window_start_timestamp + datetime.timedelta(
                seconds=sim_time * point_index / points_per_window
            )
            append_reading(
                conn,
                simulated_timestamp.isoformat(),
                values,
                input_values,
                state,
            )
        elapsed = time.monotonic() - cycle_started
        time.sleep(max(0.0, write_freq - elapsed))


if __name__ == "__main__":
    main()
