
import json
import os

from dotenv import load_dotenv

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from langchain_core.messages import HumanMessage

from graph import build_graph


load_dotenv()


def main():

    print("\n========== BOUNDED RESEARCH AGENT ==========")

    user_request = input("\nEnter your request: ").strip()

    if not user_request:
        print("Please enter a request.")
        return

    # Reuse the same ID to continue a conversation.
    thread_id = input(
        "Enter Thread ID [laptop-demo]: "
    ).strip() or "laptop-demo"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    initial_state = {
        "messages": [
            HumanMessage(content=user_request)
        ],
        "iterations": 0,
        "status": "running",
        "approval_status": "pending"
    }

    # SQLite connection and checkpointer lifecycle
    with SqliteSaver.from_conn_string(
        "checkpoints.sqlite"
    ) as checkpointer:

        graph = build_graph(checkpointer)

        print("\n[APPLICATION] Starting graph execution...")

        try:

            result = graph.invoke(
                initial_state,
                config=config
            )

            # Handle one or more human approval pauses
            while result.get("__interrupt__"):

                interrupt_info = result["__interrupt__"][0]

                print("\n========== HUMAN APPROVAL ==========")

                print(
                    json.dumps(
                        interrupt_info.value,
                        indent=4
                    )
                )

                decision = input(
                    "\nApprove tool execution? (yes/no): "
                ).strip().lower()

                approved = decision in {"yes", "y"}

                result = graph.invoke(
                    Command(
                        resume={
                            "approved": approved
                        }
                    ),
                    config=config
                )

            print("\n========== FINAL RESULT ==========")

            print(
                json.dumps(
                    result.get("final_response", {}),
                    indent=4,
                    ensure_ascii=False
                )
            )

            print("\n========== EXECUTION SUMMARY ==========")
            print("Thread ID:", thread_id)
            print("Iterations:", result.get("iterations"))
            print("Status:", result.get("status"))

            if result.get("error"):
                print("Error:", result["error"])

        except Exception as exc:

            print("\n[APPLICATION ERROR]")
            print(str(exc))


if __name__ == "__main__":
    main()
