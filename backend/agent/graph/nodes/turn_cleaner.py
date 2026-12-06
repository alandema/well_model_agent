
from langgraph.types import Overwrite
from agent.graph.states import AgentState


class TurnCleanerNode:

    def __init__(self):
        pass

    def __call__(self, state: AgentState) -> dict:
        messages = state["messages"]
        # strip out all tool messages, as they are not relevant to the next turn
        new_messages = []
        for m in messages:
            if m.type == 'human':
                new_messages.append(m)
            if m.type == 'ai' and len(m.tool_calls) == 0:
                new_messages.append(m)
        return {
            "messages": Overwrite(new_messages)
        }
