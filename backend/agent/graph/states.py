from operator import add
from typing import Annotated, Any

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """State for the evaluator-optimizer production workflow."""

    run_id: Annotated[int, add] = 0
    stored_sensor_readings: dict[str, list[Any]]
