
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

from state import AgentState
from tools import TOOLS

load_dotenv()


# Initialize LLM
llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=0
)


# Connect tools with LLM
llm_with_tools = llm.bind_tools(TOOLS)


SYSTEM_PROMPT = """
You are a bounded research assistant.

Available tools:

1. search_product:
   Retrieve product information and price.

2. knowledge_lookup:
   Retrieve stored business information.

3. calculator:
   Perform percentage and addition calculations.

Rules:

- Use search_product to retrieve product prices.
- Never invent product prices.
- Use knowledge_lookup to retrieve GST rates.
- Never invent GST rates.
- For GST use this exact key format:
  gst_rates.<product_name_in_lowercase>

Example:
gst_rates.laptop

- Use calculator for all mathematical operations.
- Calculate GST before calculating the final amount.
- Use tool results to answer the user.
- If information is unavailable, clearly report it.
"""


def agent_node(state: AgentState):

    print("\n[AGENT] Thinking and deciding...")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state.get("messages", [])
    ]

    response = llm_with_tools.invoke(messages)

    current_iterations = state.get("iterations", 0)

    print("[AGENT] Decision completed.")

    return {
        "messages": [response],
        "iterations": current_iterations + 1,
        "status": "running"
    }
