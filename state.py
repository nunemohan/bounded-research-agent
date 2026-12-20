
from typing import TypedDict, Annotated, Optional, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):

    # Conversation history
    messages: Annotated[list[AnyMessage], add_messages]

    # Execution controls
    iterations: int
    status: str
    error: Optional[str]

    # Human approval
    approval_status: str

    # Structured final response
    final_response: Optional[dict[str, Any]]
