
import json
import time

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, RetryPolicy

from langchain_core.messages import AIMessage, ToolMessage

from state import AgentState
from nodes import agent_node, finalize_node
from tools import TOOLS


MAX_ITERATIONS = 5
MAX_TOOL_ATTEMPTS = 3


# ----------------------------------
# 1. Tool Node
# ----------------------------------

tool_node = ToolNode(
    TOOLS,
    handle_tool_errors=False
)


# ----------------------------------
# 2. Tool Execution with Retry
# ----------------------------------

def execute_tools_with_retry(state: AgentState):

    print("\n[TOOLS] Executing requested tools...")

    last_message = state["messages"][-1]

    for attempt in range(1, MAX_TOOL_ATTEMPTS + 1):

        try:

            result = tool_node.invoke(state)

            print("[TOOLS] Execution successful.")

            return result

        except (TimeoutError, ConnectionError) as exc:

            print(
                f"[TOOLS] Temporary failure. "
                f"Attempt {attempt}/{MAX_TOOL_ATTEMPTS}: {exc}"
            )

            if attempt < MAX_TOOL_ATTEMPTS:
                time.sleep(attempt)
                continue

            error_message = str(exc)

        except Exception as exc:

            print(f"[TOOLS] Non-retryable failure: {exc}")

            error_message = str(exc)
            break

    # Return errors as ToolMessages so the agent can observe them.
    error_messages = []

    for call in last_message.tool_calls:

        error_messages.append(
            ToolMessage(
                content=json.dumps({
                    "status": "error",
                    "message": error_message
                }),
                tool_call_id=call["id"],
                name=call["name"]
            )
        )

    return {
        "messages": error_messages,
        "error": error_message
    }


# ----------------------------------
# 3. Human Approval Node
# ----------------------------------

def approval_node(state: AgentState):

    last_message = state["messages"][-1]

    requested_tools = [
        {
            "name": call["name"],
            "arguments": call["args"]
        }
        for call in last_message.tool_calls
    ]

    approval = interrupt({
        "message": "Human approval required before tool execution.",
        "requested_tools": requested_tools
    })

    approved = (
        isinstance(approval, dict)
        and approval.get("approved") is True
    )

    print(
        "\n[APPROVAL]",
        "Approved" if approved else "Rejected"
    )

    return {
        "approval_status": (
            "approved" if approved else "rejected"
        )
    }


# ----------------------------------
# 4. Approval Rejection Node
# ----------------------------------

def rejection_node(state: AgentState):

    print("\n[CONTROL] Tool execution rejected by user.")

    return {
        "status": "rejected",
        "final_response": {
            "status": "rejected",
            "answer": "Tool execution was not approved by the user.",
            "product_name": None,
            "base_price": None,
            "gst_rate": None,
            "gst_amount": None,
            "final_amount": None
        }
    }


# ----------------------------------
# 5. Iteration Limit Node
# ----------------------------------

def iteration_limit_node(state: AgentState):

    print("\n[CONTROL] Maximum agent iterations reached.")

    return {
        "status": "stopped",
        "error": "Maximum agent iterations reached.",
        "final_response": {
            "status": "insufficient_data",
            "answer": "Execution stopped because the iteration limit was reached.",
            "product_name": None,
            "base_price": None,
            "gst_rate": None,
            "gst_amount": None,
            "final_amount": None
        }
    }


# ----------------------------------
# 6. Route After Agent
# ----------------------------------

def route_after_agent(state: AgentState):

    last_message = state["messages"][-1]

    if (
        isinstance(last_message, AIMessage)
        and last_message.tool_calls
    ):

        if state.get("iterations", 0) >= MAX_ITERATIONS:
            return "limit"

        return "approval"

    return "finalize"


# ----------------------------------
# 7. Route After Approval
# ----------------------------------

def route_after_approval(state: AgentState):

    if state.get("approval_status") == "approved":
        return "tools"

    return "rejected"


# ----------------------------------
# 8. Build StateGraph
# ----------------------------------

def build_graph(checkpointer):

    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node(
        "agent",
        agent_node,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_interval=1.0,
            max_interval=5.0
        )
    )

    workflow.add_node(
        "approval",
        approval_node
    )

    workflow.add_node(
        "tools",
        execute_tools_with_retry
    )

    workflow.add_node(
        "finalize",
        finalize_node
    )

    workflow.add_node(
        "rejected",
        rejection_node
    )

    workflow.add_node(
        "limit",
        iteration_limit_node
    )

    # Entry
    workflow.add_edge(START, "agent")

    # Agent routing
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "approval": "approval",
            "finalize": "finalize",
            "limit": "limit"
        }
    )

    # Human approval routing
    workflow.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "tools": "tools",
            "rejected": "rejected"
        }
    )

    # Tool results return to agent
    workflow.add_edge("tools", "agent")

    # Terminal nodes
    workflow.add_edge("finalize", END)
    workflow.add_edge("rejected", END)
    workflow.add_edge("limit", END)

    # Compile with persistent checkpointer
    return workflow.compile(
        checkpointer=checkpointer
    )
