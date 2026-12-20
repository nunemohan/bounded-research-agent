
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from graph import graph


def main():

    user_request = """
    Find Laptop price, retrieve applicable GST rate,
    calculate GST and provide the final amount.
    """

    # Initial State
    initial_state = {
        "messages": [
            HumanMessage(content=user_request)
        ],
        "iterations": 0,
        "status": "running"
    }

    print("\n========== USER REQUEST ==========")
    print(user_request)

    # Execute complete LangGraph workflow
    result = graph.invoke(
        initial_state,
        config={"recursion_limit": 20}
    )

    print("\n========== EXECUTION TRACE ==========")

    for message in result["messages"]:

        if isinstance(message, HumanMessage):
            print("\nUSER:")
            print(message.content)

        elif isinstance(message, AIMessage):

            if message.tool_calls:
                print("\nAGENT TOOL DECISIONS:")

                for tool_call in message.tool_calls:
                    print(
                        tool_call["name"],
                        tool_call["args"]
                    )

            elif message.content:
                print("\nAGENT RESPONSE:")
                print(message.content)

        elif isinstance(message, ToolMessage):
            print(f"\nTOOL RESULT ({message.name}):")
            print(message.content)

    print("\n========== EXECUTION SUMMARY ==========")
    print("Iterations:", result.get("iterations"))
    print("Status:", result.get("status", "completed"))

    if result.get("error"):
        print("Error:", result["error"])


if __name__ == "__main__":
    main()
