
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AIMessage

from state import AgentState
from nodes import agent_node
from tools import TOOLS


# Maximum number of Agent Node executions
MAX_ITERATIONS = 5


# ----------------------------------
# 1. Create Tool Node
# ----------------------------------

tool_node = ToolNode(TOOLS)


# ----------------------------------
# 2. Iteration Limit Node
# ----------------------------------

def iteration_limit_node(state: AgentState):

    print("\n[CONTROL] Maximum iterations reached.")

    return {
        "messages": [
            AIMessage(
                content=(
                    "I stopped because the maximum execution "
                    "limit was reached. Please try a simpler request."
                )
            )
        ],
        "status": "stopped",
        "error": "Maximum iterations reached"
    }


# ----------------------------------
# 3. Conditional Routing
# ----------------------------------

def route_after_agent(state: AgentState):

    # Check whether the LLM requested tools
    decision = tools_condition(state)

    # If no tools are requested, finish
    if decision == END:
        print("\n[ROUTER] No more tool calls. Ending.")
        return END

    # If tool calls are requested, check the limit
    if state.get("iterations", 0) >= MAX_ITERATIONS:
        print("\n[ROUTER] Iteration limit reached.")
        return "limit"

    print("\n[ROUTER] Routing to Tool Node.")

    return "tools"


# ----------------------------------
# 4. Build StateGraph
# ----------------------------------

workflow = StateGraph(AgentState)


# ----------------------------------
# 5. Register Nodes
# ----------------------------------

workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_node("limit", iteration_limit_node)


# ----------------------------------
# 6. Define Entry Point
# ----------------------------------

workflow.add_edge(START, "agent")


# ----------------------------------
# 7. Define Conditional Edges
# ----------------------------------

workflow.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        END: END,
        "limit": "limit"
    }
)


# ----------------------------------
# 8. Create Cyclic Edge
# ----------------------------------

workflow.add_edge("tools", "agent")


# ----------------------------------
# 9. Stop Edge
# ----------------------------------

workflow.add_edge("limit", END)


# ----------------------------------
# 10. Compile Graph
# ----------------------------------

graph = workflow.compile()


def finalize_node(state: AgentState):

    print("\n[CONTROL] Agent execution completed.")

    return {
        "status": "completed",
        "error": None
    }

workflow.add_node("finalize", finalize_node)