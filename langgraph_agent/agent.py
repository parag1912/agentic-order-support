"""
Fan Gear Order Support — LangGraph Agent (Phase 4)

Drop-in replacement for agent.OrderSupportAgent with the same .chat() → TurnResult
interface. Backed by a LangGraph state graph instead of a hand-rolled tool-use loop.

Key differences from Phase 2:
  • Intent is classified up-front by a dedicated LLM call (explicit vs implicit)
  • Routing to the correct tool is a Python conditional, not LLM heuristics
  • Tool calls go directly to Python functions (no MCP subprocess per turn)
  • Conversation history is stored as LangChain BaseMessage objects

Usage:
    from langgraph_agent.agent import LangGraphAgent
    agent = LangGraphAgent()
    result = agent.chat("What's the status of order ORD-1001?")
    print(result.text)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from agent.agent import ToolCall, TurnResult  # reuse shared data types
from langgraph_agent.graph import FanGearState, build_graph, _DEFAULT_MODEL, _SYSTEM_PROMPT_PATH

logger = logging.getLogger(__name__)


class LangGraphAgent:
    """
    Stateful multi-turn customer support agent built on a LangGraph state graph.

    Maintains conversation history as LangChain messages across turns.
    On each turn a fresh graph execution runs through:
      classify → (execute_tool → generate_response) | direct_response

    Example:
        agent = LangGraphAgent()
        result = agent.chat("Can I return ORD-1001?")
        print(result.text)
        result2 = agent.chat("Yes, please go ahead.")  # agent remembers eligibility
    """

    def __init__(self, model: str = _DEFAULT_MODEL, system_prompt: str | None = None):
        self.model = model
        self.system = system_prompt or _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
        self.history: list[BaseMessage] = []
        self._graph = build_graph(model=model, system_prompt=self.system)

    def chat(self, user_message: str) -> TurnResult:
        """
        Process one user turn and return the agent's response.

        The full conversation history (including prior tool-result context) is
        passed to the graph so the classifier can detect multi-turn patterns
        (e.g., "user confirmed return after eligibility check").
        """
        user_msg = HumanMessage(content=user_message)

        initial_state: FanGearState = {
            "messages": self.history + [user_msg],
            "intent": None,
            "extracted": {},
            "tool_result": None,
            "tool_calls_log": [],
            "response": "",
        }

        final_state: FanGearState = self._graph.invoke(initial_state)

        response_text = final_state.get("response") or "(no response)"
        raw_log = final_state.get("tool_calls_log") or []

        # Append this turn to persistent history
        self.history = list(final_state["messages"]) + [AIMessage(content=response_text)]

        tool_calls = [
            ToolCall(name=tc["name"], input=tc["input"], output=tc["output"])
            for tc in raw_log
        ]

        logger.debug(
            "turn complete | intent=%s tools=%s",
            final_state.get("intent"),
            [tc.name for tc in tool_calls],
        )

        return TurnResult(text=response_text, tool_calls=tool_calls)

    def reset(self) -> None:
        """Clear conversation history to start a fresh session."""
        self.history = []
