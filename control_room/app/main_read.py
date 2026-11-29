"""Minimal control-room Streamlit app.

Reads mapped sensor channels from SQLite and displays one line chart per
sensor, refreshing every ``data_read_freq`` seconds. Each stored cell is
``"<value> <unit>"``; the reader splits it back into a number and a unit.
"""

import json
import os
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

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

# SQLite channel column -> display label.
SENSOR_CHANNEL_MAPS = {
    entry["channel"]: entry["label"] for entry in _SENSOR_MAPPINGS.values()
}


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def split_value_unit(cell: str) -> tuple[float | None, str]:
    """Split a stored ``"<value> <unit>"`` cell into its number and unit."""
    if cell is None:
        return None, ""
    parts = str(cell).split(maxsplit=1)
    try:
        value = float(parts[0])
    except (IndexError, ValueError):
        return None, ""
    return value, parts[1] if len(parts) > 1 else ""


def read_readings(db_path: str, limit: int) -> tuple[pd.DataFrame, dict]:
    """Return the readings frame plus the unit found in each channel column."""
    channels = list(SENSOR_CHANNEL_MAPS)
    channel_columns = ", ".join(channels)
    conn = sqlite3.connect(db_path, timeout=5)
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        rows = conn.execute(
            f"SELECT timestamp, {channel_columns} FROM sensor_readings "
            "ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    rows.reverse()
    df = pd.DataFrame(rows, columns=["timestamp", *channels])
    units = {}
    for channel in channels:
        parsed = [split_value_unit(cell) for cell in df[channel]]
        df[channel] = [value for value, _ in parsed]
        # The unit is constant per channel; take the latest non-empty one.
        units[channel] = next(
            (unit for _, unit in reversed(parsed) if unit), "")
    return df, units


st.set_page_config(page_title="Control room", layout="wide")
st.title("Control room")

config = load_config()

db_path = config["db_path"]
if not os.path.isabs(db_path):
    db_path = os.path.join(CONTROL_ROOM_DIR, db_path)

if not os.path.exists(db_path):
    st.error("Database not found. Run scripts/db_prepare.py first.")
    st.stop()

HISTORY_ROWS = st.slider(
    "Number of historical rows to display",
    min_value=10,
    max_value=1000,
)


@st.fragment(run_every=config["data_read_freq"])
def show_readings() -> None:
    df, units = read_readings(db_path, HISTORY_ROWS)
    if df.empty:
        st.write("No data available.")
        return
    post_script_template = """
            const gd = document.getElementById('{plot_id}');
            const storageKey = __STORAGE_KEY__;
            const readView = () => {
                try { return JSON.parse(localStorage.getItem(storageKey) || '{}'); }
                catch (_) { return {}; }
            };
            const savedView = readView();
            if (Object.keys(savedView).length) Plotly.relayout(gd, savedView);
            gd.on('plotly_relayout', (event) => {
                const view = readView();
                for (const axis of ['xaxis', 'yaxis']) {
                    if (event[`${axis}.autorange`]) {
                        delete view[`${axis}.range[0]`];
                        delete view[`${axis}.range[1]`];
                    } else {
                        for (const bound of ['range[0]', 'range[1]']) {
                            const key = `${axis}.${bound}`;
                            if (event[key] !== undefined) view[key] = event[key];
                        }
                    }
                }
                try {
                    if (Object.keys(view).length) localStorage.setItem(storageKey, JSON.stringify(view));
                    else localStorage.removeItem(storageKey);
                } catch (_) {}
            });
        """
    for channel, sensor_name in SENSOR_CHANNEL_MAPS.items():
        unit = units.get(channel, "")
        axis_label = f"{sensor_name} ({unit})" if unit else sensor_name
        fig = px.line(
            df,
            x="timestamp",
            y=channel,
            labels={"timestamp": "Timestamp", channel: axis_label},
        )
        chart_html = fig.to_html(
            full_html=False,
            include_plotlyjs="cdn",
            post_script=post_script_template.replace(
                "__STORAGE_KEY__", json.dumps(f"control-room-{channel}-view")
            ),
        )
        st.subheader(sensor_name)
        st.iframe(chart_html, height=500)


show_readings()
