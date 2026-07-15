"""
Fan Gear Order Support — CLI chat interface (Phase 2)

Quick way to test the agent without launching Streamlit.

Run from fan-gear-agent/:
    python agent/cli.py
    python agent/cli.py --debug      # prints which tools were called
    python agent/cli.py --model claude-opus-4-7
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running as: python agent/cli.py from fan-gear-agent/
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.agent import OrderSupportAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Fan Gear Support Agent CLI")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Claude model ID")
    parser.add_argument("--debug", action="store_true", help="Print tool call details")
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format="%(message)s")

    print("=" * 60)
    print("  Fan Gear Order Support Agent")
    print("  Type 'quit' to exit · 'reset' to start a new conversation")
    print("=" * 60)
    print()

    agent = OrderSupportAgent(model=args.model)

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if cmd == "reset":
            agent.reset()
            print("[Conversation reset]\n")
            continue

        print("Agent: ", end="", flush=True)
        try:
            result = agent.chat(user_input)
            print(result.text)
            if args.debug and result.tool_calls:
                print(f"\n  [Tools called: {', '.join(tc.name for tc in result.tool_calls)}]")
        except Exception as exc:
            print(f"[Error: {exc}]")
        print()


if __name__ == "__main__":
    main()
