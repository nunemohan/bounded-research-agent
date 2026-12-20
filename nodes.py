
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional, Literal

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

from state import AgentState
from tools import TOOLS


load_dotenv()


# ----------------------------------
# 1. Initialize LLM
# ----------------------------------

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=0
)


llm_with_tools = llm.bind_tools(TOOLS)


# ----------------------------------
# 2. Structured Output Schema
# ----------------------------------

class FinalAnswer(BaseModel):

    status: Literal["completed", "insufficient_data"]

    answer: str = Field(
        description="Human-readable final answer"
    )

    product_name: Optional[str] = None

    base_price: Optional[float] = None

    gst_rate: Optional[float] = None

    gst_amount: Optional[float] = None

    final_amount: Optional[float] = None


structured_llm = llm.with_structured_output(FinalAnswer)


# ----------------------------------
# 3. System Prompt
# ----------------------------------

SYSTEM_PROMPT = """
You are a bounded research assistant.

Available tools:

1. search_product
2. knowledge_lookup
3. calculator

Rules:

- Retrieve product prices using search_product.
- Retrieve GST using knowledge_lookup.
- Use this GST key format:
  gst_rates.<product_name_in_lowercase>
- Use calculator for all mathematical operations.
- Never invent prices or GST rates.
- Use actual tool results.
- If information is unavailable, clearly report it.
"""


# ----------------------------------
# 4. Agent Node
# ----------------------------------

def agent_node(state: AgentState):

    print("\n[AGENT] Thinking...")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state.get("messages", [])
    ]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1,
        "status": "running"
    }


# ----------------------------------
# 5. Finalization Node
# ----------------------------------

def finalize_node(state: AgentState):

    print("\n[FINALIZE] Generating structured response...")

    final_prompt = SystemMessage(
        content="""
        Generate a structured final response.

        Important:
        - Use only facts present in the conversation and tool results.
        - Do not invent prices, GST rates or calculations.
        - If required information is missing, use status
          insufficient_data.
        - Populate numeric fields only when supported by tool results.
        """
    )

    try:

        result = structured_llm.invoke(
            [
                final_prompt,
                *state.get("messages", [])
            ]
        )

        return {
            "final_response": result.model_dump(),
            "status": result.status,
            "error": None
        }

    except Exception as exc:

        return {
            "status": "failed",
            "error": str(exc),
            "final_response": {
                "status": "insufficient_data",
                "answer": "Unable to generate the structured response.",
                "product_name": None,
                "base_price": None,
                "gst_rate": None,
                "gst_amount": None,
                "final_amount": None
            }
        }
