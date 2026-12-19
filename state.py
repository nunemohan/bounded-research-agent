from typing import TypedDict, Annotated, Optional
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):

    # Conversation history
    messages: Annotated[list[AnyMessage], add_messages]

    # Product information
    product_name: Optional[str]
    base_price: Optional[float]

    # GST information
    gst_rate: Optional[float]
    gst_amount: Optional[float]

    # Final result
    final_amount: Optional[float]

    # Execution controls
    iterations: int
    status: str
    error: Optional[str]