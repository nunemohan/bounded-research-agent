import json
from pathlib import Path

from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.tools import tool


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# -----------------------------
# TOOL 1: SEARCH PRODUCT
# -----------------------------

class SearchProductInput(BaseModel):

    product_name: str = Field(
        min_length=1,
        description="Name of the product to search"
    )


@tool(args_schema=SearchProductInput)
def search_product(product_name: str) -> dict:
    """Search for a product and retrieve its price."""

    file_path = DATA_DIR / "products.json"

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for product in data["products"]:

        if product["product_name"].lower() == product_name.strip().lower():

            return {
                "status": "success",
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "price": product["price"],
                "category": product["category"]
            }

    return {
        "status": "not_found",
        "message": f"Product {product_name} not found"
    }

# -----------------------------
# TOOL 2: CALCULATOR
# -----------------------------

class CalculatorInput(BaseModel):

    operation: Literal["percentage", "add"] = Field(
        description="Calculation operation"
    )

    value1: float = Field(
        ge=0,
        description="First numeric value"
    )

    value2: float = Field(
        ge=0,
        description="Second numeric value"
    )


@tool(args_schema=CalculatorInput)
def calculator(
    operation: str,
    value1: float,
    value2: float
) -> dict:
    """Perform percentage or addition calculations."""

    if operation == "percentage":

        result = value1 * value2 / 100

    elif operation == "add":

        result = value1 + value2

    else:

        return {
            "status": "error",
            "message": "Unsupported calculation operation"
        }

    return {
        "status": "success",
        "operation": operation,
        "result": round(result, 2)
    }


# -----------------------------
# TOOL 3: KNOWLEDGE LOOKUP
# -----------------------------

class KnowledgeLookupInput(BaseModel):

    key: str = Field(
        min_length=1,
        description="Knowledge key to retrieve"
    )


@tool(args_schema=KnowledgeLookupInput)
def knowledge_lookup(key: str) -> dict:
    """Retrieve stored business information."""

    file_path = DATA_DIR / "knowledge.json"

    with open(file_path, "r", encoding="utf-8") as file:
        knowledge = json.load(file)

    current = knowledge

    for part in key.split("."):

        if not isinstance(current, dict) or part not in current:

            return {
                "status": "not_found",
                "message": f"Knowledge key '{key}' not found"
            }

        current = current[part]

    return {
        "status": "success",
        "key": key,
        "value": current
    }


# All available tools
TOOLS = [
    search_product,
    calculator,
    knowledge_lookup
]