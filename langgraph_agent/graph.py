"""
Fan Gear Order Support — LangGraph State Graph (Phase 4)

Explicit intent classification → deterministic routing → direct Python tool calls.
Contrasts with Phase 2's hand-rolled tool-use loop: here the routing logic is in
Python code, not left to the LLM's tool-selection heuristics.

Graph flow:
    START → classify → route → {
        execute_tool → generate_response → END
        direct_response → END
    }
"""

from __future__ import annotations

import json
import logging
import operator
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv(_ROOT / ".env")

from mcp_server.database import get_order, get_orders_by_customer, set_order_status
from mcp_server.embeddings import get_searcher

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_PATH = _ROOT / "agent" / "system_prompt.txt"
_DEFAULT_MODEL = "claude-sonnet-4-6"
_RETURN_WINDOW_DAYS = 30


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class FanGearState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    intent: str | None
    extracted: dict                              # {order_id, customer_id, reason, query, missing_info}
    tool_result: str | None
    tool_calls_log: Annotated[list[dict], operator.add]   # [{name, input, output}]
    response: str


# ---------------------------------------------------------------------------
# Structured output for intent classification
# ---------------------------------------------------------------------------


class IntentResult(BaseModel):
    """Structured intent extracted from the latest customer message."""

    intent: Literal[
        "order_status",
        "order_history",
        "return_eligibility",
        "initiate_return",
        "policy",
        "needs_clarification",
        "out_of_scope",
    ]
    order_id: Optional[str] = None
    customer_id: Optional[str] = None
    reason: Optional[str] = None          # return reason (initiate_return only)
    query: Optional[str] = None           # policy search query
    missing_info: Optional[str] = None    # what's needed (needs_clarification only)


_CLASSIFIER_SYSTEM = """\
You are an intent classifier for a fan merchandise customer support system.

Given the conversation history (for context) and the latest user message,
classify the user's intent into exactly one of these categories:

order_status      — user wants the status of a specific order; extract order_id
order_history     — user wants to see all their past orders; extract customer_id
return_eligibility — user wants to CHECK whether they CAN return an order; extract order_id
initiate_return   — user wants to START a return they have ALREADY confirmed is eligible
policy            — user is asking about return policy, timelines, or store rules; set query
needs_clarification — request is valid but a required field (order_id / customer_id) is missing
out_of_scope      — completely unrelated to orders, returns, or policy

CRITICAL — initiate_return vs return_eligibility:
  • If the user says "I want to return ORD-XXXX" (no prior context) → return_eligibility
  • Only use initiate_return when BOTH of these are true in this conversation:
      1. An earlier assistant message explicitly confirmed the order IS eligible for return
      2. The user is now affirming they want to proceed ("yes", "go ahead", "please", "do it")
  If in doubt, prefer return_eligibility over initiate_return.

Extract fields only when present and unambiguous:
  order_id     : format ORD-XXXX (e.g. ORD-1001)
  customer_id  : format CUST-XXX (e.g. CUST-002)
  reason       : brief return reason (for initiate_return)
  query        : reformulate the policy question as a search query
  missing_info : describe what info is missing (for needs_clarification)
"""


# ---------------------------------------------------------------------------
# Eligibility helper (mirrors mcp_server/server.py logic)
# ---------------------------------------------------------------------------


def _check_eligibility(order_id: str | None) -> dict:
    """Apply the same eligibility rules as the MCP server's check_return_eligibility."""
    if not order_id:
        return {"eligible": False, "reason": "No order ID provided."}

    order = get_order(order_id)
    if order is None:
        return {"eligible": False, "reason": f"Order {order_id!r} not found."}

    if order["status"] not in ("delivered",):
        return {
            "eligible": False,
            "reason": (
                f"Order status is '{order['status']}'; "
                "only delivered orders are eligible for return."
            ),
        }

    if order["final_sale"]:
        return {
            "eligible": False,
            "reason": "This order contains Final Sale items which cannot be returned or exchanged.",
        }

    order_date = date.fromisoformat(order["order_date"])
    days_since = (date.today() - order_date).days
    if days_since > _RETURN_WINDOW_DAYS:
        return {
            "eligible": False,
            "reason": (
                f"Return window expired. Order was delivered {days_since} days ago "
                f"(limit: {_RETURN_WINDOW_DAYS} days)."
            ),
        }

    return {
        "eligible": True,
        "order_id": order_id,
        "days_remaining": _RETURN_WINDOW_DAYS - days_since,
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph(model: str = _DEFAULT_MODEL, system_prompt: str | None = None):
    """
    Compile and return the LangGraph state graph.

    Accepts an optional system_prompt override so the eval harness can swap
    prompts without re-loading the model.
    """
    sp = system_prompt or _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    llm = ChatAnthropic(model=model, temperature=0)
    classifier_llm = llm.with_structured_output(IntentResult)

    # ------------------------------------------------------------------
    # Node: classify
    # ------------------------------------------------------------------

    def classify(state: FanGearState) -> dict:
        """LLM call to extract intent + entities from the latest message."""
        classify_msgs = [SystemMessage(content=_CLASSIFIER_SYSTEM)] + list(state["messages"][-10:])
        result: IntentResult = classifier_llm.invoke(classify_msgs)
        logger.debug("classify → intent=%s extracted=%s", result.intent, result.model_dump())
        return {
            "intent": result.intent,
            "extracted": {
                "order_id": result.order_id,
                "customer_id": result.customer_id,
                "reason": result.reason,
                "query": result.query,
                "missing_info": result.missing_info,
            },
        }

    # ------------------------------------------------------------------
    # Node: execute_tool
    # ------------------------------------------------------------------

    def execute_tool(state: FanGearState) -> dict:
        """
        Call the appropriate data layer function based on classified intent.

        Tool calls are made directly to Python functions (not via MCP stdio)
        but logged with the same tool names the MCP server exposes, so the
        eval harness sees identical tool_call records regardless of agent type.
        """
        intent = state["intent"]
        ex = state["extracted"]

        if intent == "order_status":
            order_id = ex.get("order_id")
            tool_name = "get_order_status"
            tool_input = {"order_id": order_id}
            order = get_order(order_id) if order_id else None
            tool_output = (
                json.dumps(order)
                if order
                else json.dumps({"error": f"Order {order_id!r} not found."})
            )

        elif intent == "order_history":
            customer_id = ex.get("customer_id")
            tool_name = "get_order_history"
            tool_input = {"customer_id": customer_id}
            orders = get_orders_by_customer(customer_id) if customer_id else []
            tool_output = json.dumps(orders)

        elif intent == "return_eligibility":
            order_id = ex.get("order_id")
            tool_name = "check_return_eligibility"
            tool_input = {"order_id": order_id}
            tool_output = json.dumps(_check_eligibility(order_id))

        elif intent == "initiate_return":
            order_id = ex.get("order_id")
            reason = ex.get("reason") or "customer request"
            tool_name = "initiate_return"
            tool_input = {"order_id": order_id, "reason": reason}
            elig = _check_eligibility(order_id)
            if not elig["eligible"]:
                result_dict = {
                    "success": False,
                    "message": f"Cannot initiate return: {elig['reason']}",
                }
            else:
                set_order_status(order_id, "returned")
                return_id = f"RET-{uuid.uuid4().hex[:8].upper()}"
                result_dict = {
                    "success": True,
                    "return_id": return_id,
                    "order_id": order_id,
                    "reason": reason,
                    "message": (
                        f"Return {return_id} initiated. "
                        "Refund to original payment method in 5-10 business days."
                    ),
                }
            tool_output = json.dumps(result_dict)

        elif intent == "policy":
            query = ex.get("query") or ""
            tool_name = "search_policy"
            tool_input = {"query": query}
            results = get_searcher().search(query)
            tool_output = json.dumps(results)

        else:
            return {"tool_result": None, "tool_calls_log": []}

        logger.debug("execute_tool → %s(%s) = %s", tool_name, tool_input, tool_output[:120])
        return {
            "tool_result": tool_output,
            "tool_calls_log": [{"name": tool_name, "input": tool_input, "output": tool_output}],
        }

    # ------------------------------------------------------------------
    # Node: generate_response
    # ------------------------------------------------------------------

    def generate_response(state: FanGearState) -> dict:
        """
        LLM call to compose the final customer-facing response.

        Injects the tool result into the system prompt so Claude can reference
        it without needing a separate tool-result message in the chat history.
        """
        tool_result = state["tool_result"] or "{}"
        augmented_system = (
            f"{sp}\n\n"
            "---\n"
            f"Data retrieved for this request:\n{tool_result}\n"
            "---\n"
            "Use the data above to answer the customer's question. "
            "Do not mention internal tool names or raw JSON."
        )
        response_msgs = [SystemMessage(content=augmented_system)] + list(state["messages"])
        ai_msg = llm.invoke(response_msgs)
        return {"response": ai_msg.content}

    # ------------------------------------------------------------------
    # Node: direct_response
    # ------------------------------------------------------------------

    def direct_response(state: FanGearState) -> dict:
        """
        LLM call for intents that don't need a tool (clarification, out-of-scope).
        """
        response_msgs = [SystemMessage(content=sp)] + list(state["messages"])
        ai_msg = llm.invoke(response_msgs)
        return {"response": ai_msg.content}

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_after_classify(state: FanGearState) -> str:
        if state["intent"] in ("needs_clarification", "out_of_scope"):
            return "direct_response"
        return "execute_tool"

    # ------------------------------------------------------------------
    # Assemble graph
    # ------------------------------------------------------------------

    graph = StateGraph(FanGearState)
    graph.add_node("classify", classify)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("generate_response", generate_response)
    graph.add_node("direct_response", direct_response)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {"execute_tool": "execute_tool", "direct_response": "direct_response"},
    )
    graph.add_edge("execute_tool", "generate_response")
    graph.add_edge("generate_response", END)
    graph.add_edge("direct_response", END)

    return graph.compile()
