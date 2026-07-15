"""
Fan Gear Order Support — Core Agent (Phase 2)

Hand-rolled tool-use loop using the Anthropic Python SDK and the MCP client.
The agent:
  • Maintains multi-turn conversation history (including tool call turns)
  • Connects to the MCP server via stdio on each turn
  • Loops until Claude stops requesting tool calls
  • Returns a TurnResult with the response text + a log of every tool call made

Usage:
    from agent.agent import OrderSupportAgent
    agent = OrderSupportAgent()
    result = agent.chat("What's the status of order ORD-1001?")
    print(result.text)
"""

import asyncio
import concurrent.futures
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_SYSTEM_PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"
_DEFAULT_MODEL = "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    name: str
    input: dict
    output: str  # raw JSON string from MCP

    @property
    def output_preview(self) -> str:
        """Pretty-printed output, capped at 600 chars for display."""
        try:
            return json.dumps(json.loads(self.output), indent=2)[:600]
        except Exception:
            return self.output[:600]


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_system_prompt() -> str:
    return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()


def _mcp_server_params() -> StdioServerParameters:
    """
    Launch run_server.py as a subprocess.
    Python automatically prepends the script's directory (fan-gear-agent/)
    to sys.path, so `from mcp_server.server import mcp` resolves correctly
    regardless of the caller's working directory.
    """
    return StdioServerParameters(
        command=sys.executable,
        args=[str(_PROJECT_ROOT / "run_server.py")],
        env=None,  # inherit parent env (ANTHROPIC_API_KEY, etc.)
    )


def _to_claude_tools(mcp_tools) -> list[dict]:
    """Convert MCP Tool objects to the Anthropic API tool format."""
    return [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.inputSchema,
        }
        for t in mcp_tools
    ]


def _serialize_content(blocks) -> list[dict]:
    """
    Convert Anthropic SDK ContentBlock objects to plain dicts for the
    message history. This ensures the history is JSON-serializable and
    unambiguously structured for subsequent API calls.
    """
    result = []
    for b in blocks:
        if b.type == "text":
            result.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            result.append({
                "type": "tool_use",
                "id": b.id,
                "name": b.name,
                "input": dict(b.input),
            })
        # Other block types (image, etc.) are not used by this agent
    return result


# ---------------------------------------------------------------------------
# Core async turn
# ---------------------------------------------------------------------------


async def _run_turn(
    messages: list[dict],
    system: str,
    model: str,
    client: Anthropic,
) -> tuple[TurnResult, list[dict]]:
    """
    One complete agent turn over MCP.

    Connects to the MCP server, then loops:
      1. Send current messages to Claude
      2. If Claude requests tool calls → execute via MCP, append results
      3. Repeat until Claude's stop_reason is "end_turn" (no more tool calls)

    Returns (TurnResult, updated_full_message_history).
    The full history includes all intermediate tool_use / tool_result turns
    so Claude has complete context on subsequent turns.
    """
    params = _mcp_server_params()
    tool_call_log: list[ToolCall] = []

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tool_list = await session.list_tools()
            claude_tools = _to_claude_tools(tool_list.tools)

            current_messages = list(messages)  # work on a copy

            while True:
                response = client.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=system,
                    tools=claude_tools,
                    messages=current_messages,
                )

                text_parts = [b.text for b in response.content if b.type == "text"]
                tool_uses = [b for b in response.content if b.type == "tool_use"]

                # Record the assistant's turn (serialised to plain dicts)
                current_messages.append({
                    "role": "assistant",
                    "content": _serialize_content(response.content),
                })

                # No tool calls — we're done
                if not tool_uses:
                    final_text = "\n".join(text_parts).strip() or "(no response)"
                    return TurnResult(text=final_text, tool_calls=tool_call_log), current_messages

                # Execute every requested tool call and collect results
                tool_results = []
                for tu in tool_uses:
                    logger.debug("→ tool call: %s %s", tu.name, tu.input)

                    mcp_result = await session.call_tool(tu.name, dict(tu.input))
                    output_text = (
                        "\n".join(c.text for c in mcp_result.content if hasattr(c, "text"))
                        if mcp_result.content
                        else json.dumps({"error": "tool returned no content"})
                    )

                    tool_call_log.append(
                        ToolCall(name=tu.name, input=dict(tu.input), output=output_text)
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": output_text,
                        **({"is_error": True} if mcp_result.isError else {}),
                    })

                    logger.debug("← %s result: %s", tu.name, output_text[:200])

                # Feed all tool results back to Claude
                current_messages.append({"role": "user", "content": tool_results})


def _unwrap_exception_group(exc: BaseException) -> BaseException:
    """Recursively unwrap anyio ExceptionGroups to surface the root cause."""
    if isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        return _unwrap_exception_group(exc.exceptions[0])
    return exc


def _run_async(coro):
    """
    Run an async coroutine from synchronous code, Streamlit-safe.

    anyio (used by the MCP SDK) wraps exceptions from task groups into
    ExceptionGroup objects. We unwrap those so callers see the real error.
    Streamlit has no running event loop in its main thread, so asyncio.run()
    works directly; the ThreadPoolExecutor path handles Jupyter / edge cases.
    """
    def _run_unwrapped(c):
        try:
            return asyncio.run(c)
        except BaseExceptionGroup as eg:
            raise _unwrap_exception_group(eg) from None

    try:
        asyncio.get_running_loop()
        # A loop is already running — delegate to a worker thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_run_unwrapped, coro).result(timeout=120)
    except RuntimeError:
        # Expected path: no running loop
        return _run_unwrapped(coro)


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class OrderSupportAgent:
    """
    Stateful multi-turn order support agent.

    Maintains the full conversation history including intermediate tool_use
    and tool_result turns, so Claude has complete context across turns.

    Example:
        agent = OrderSupportAgent()
        result = agent.chat("What's the status of ORD-1001?")
        print(result.text)
        result2 = agent.chat("Can I return it?")  # Claude remembers the context
    """

    def __init__(self, model: str = _DEFAULT_MODEL):
        self.model = model
        self.client = Anthropic()
        self.system = load_system_prompt()
        self.messages: list[dict] = []

    def chat(self, user_message: str) -> TurnResult:
        """
        Process one user turn. Returns TurnResult with the response text
        and a log of every MCP tool call made during this turn.
        """
        self.messages.append({"role": "user", "content": user_message})

        result, updated_messages = _run_async(
            _run_turn(self.messages, self.system, self.model, self.client)
        )

        # Replace history with the full updated version (includes tool turns)
        self.messages = updated_messages
        return result

    def reset(self) -> None:
        """Start a fresh conversation."""
        self.messages.clear()
