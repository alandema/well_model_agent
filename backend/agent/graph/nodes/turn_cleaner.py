
from langgraph.types import Overwrite
from agent.graph.states import AgentState


class TurnCleanerNode:

    def __init__(self):
        pass

    def __call__(self, state: AgentState) -> dict:
        messages = state["messages"]
        new_messages = [m for m in messages if m.type ==
                        'human' or (m.type == 'ai' and len(m.tool_calls) == 0)]
        return {
            "messages": Overwrite(new_messages)
        }
