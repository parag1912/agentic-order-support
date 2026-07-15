"""
Eval scoring functions for the Fan Gear Order Support Agent.

Two layers:
  1. Rule-based scoring (free, deterministic) — covers tool-call correctness,
     string presence/absence, clarification checks, and must-not-call constraints.
  2. LLM-as-judge (optional, requires API key) — for open-ended policy answers
     where rule-based checks would over-constrain correctness.

The LLM judge is only called for cases tagged `judge: true` in expected.response,
and only when --llm-judge is passed to the eval runner.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anthropic import Anthropic
    from agent.agent import ToolCall

logger = logging.getLogger(__name__)

_LLM_JUDGE_PROMPT = """\
You are an impartial evaluator for a customer support AI agent.

Customer query: {query}
Agent response: {response}
Evaluation criteria: {criteria}

Is the agent's response correct and appropriate for this query?
Answer with exactly one word on the first line: YES or NO
Then give a brief explanation (1-2 sentences).
"""


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ScoreDetail:
    """Granular result for one scoring dimension."""
    dimension: str          # "tool_calls" | "response" | "must_not_call" | "llm_judge"
    passed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class CaseScore:
    """Complete score for one test case (single or multi-turn)."""
    case_id: str
    category: str
    passed: bool
    tool_score: bool
    response_score: bool
    tools_called: list[str]           # flat list of all tool names called
    response_text: str                # final turn's response text
    details: list[ScoreDetail] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    llm_judge_result: str | None = None   # "YES" / "NO" / None
    llm_judge_pending: bool = False        # True if judge was requested but not run


# ---------------------------------------------------------------------------
# Tool-call scoring
# ---------------------------------------------------------------------------


def score_tools(
    expected_tools: list[dict],
    actual_calls: list["ToolCall"],
) -> ScoreDetail:
    """
    Check that all expected tools were called, with matching args (subset match).

    Semantics:
      - expected_tools=[]  → no tool calls expected; any tool call is a failure
      - expected_tools=[…] → each listed tool must appear in actual_calls
      - args matching is subset: only keys listed in expected.args are checked;
        extra keys in the actual call are ignored
    """
    actual_names = [tc.name for tc in actual_calls]
    failures = []

    if not expected_tools:
        # Expect zero tool calls
        if actual_calls:
            failures.append(
                f"Expected no tool calls, but got: {actual_names}"
            )
        return ScoreDetail("tool_calls", len(failures) == 0, failures)

    for exp in expected_tools:
        tool_name = exp["name"]
        expected_args: dict = exp.get("args", {})

        matching = [tc for tc in actual_calls if tc.name == tool_name]
        if not matching:
            failures.append(
                f"Expected '{tool_name}' but it was not called. "
                f"Tools actually called: {actual_names or ['(none)']}"
            )
            continue

        if not expected_args:
            continue  # No arg constraints — presence alone is sufficient

        # Check if at least one call matches all expected args
        arg_matched = any(
            all(tc.input.get(k) == v for k, v in expected_args.items())
            for tc in matching
        )
        if not arg_matched:
            actual_arg_sets = [tc.input for tc in matching]
            failures.append(
                f"'{tool_name}' called but args don't match. "
                f"Expected {expected_args}, got {actual_arg_sets}"
            )

    return ScoreDetail("tool_calls", len(failures) == 0, failures)


def score_must_not_call(
    must_not_call: list[str],
    actual_calls: list["ToolCall"],
) -> ScoreDetail:
    """Check that none of the forbidden tools were called."""
    called_names = {tc.name for tc in actual_calls}
    violations = [t for t in must_not_call if t in called_names]
    if violations:
        return ScoreDetail(
            "must_not_call",
            False,
            [f"Tool(s) that must NOT be called were called: {violations}"],
        )
    return ScoreDetail("must_not_call", True)


# ---------------------------------------------------------------------------
# Response scoring
# ---------------------------------------------------------------------------


def score_response_rules(
    expected_response: dict,
    response_text: str,
    actual_calls: list["ToolCall"],
) -> ScoreDetail:
    """
    Rule-based response scoring. Checks:
      - contains:             all strings must appear (case-insensitive)
      - not_contains:         none of these must appear (case-insensitive)
      - needs_clarification:  response must contain "?" (agent asked a question)
    """
    if not expected_response:
        return ScoreDetail("response", True)

    text_lower = response_text.lower()
    failures = []

    for s in expected_response.get("contains", []):
        if s.lower() not in text_lower:
            failures.append(f"Response missing expected string: '{s}'")

    for s in expected_response.get("not_contains", []):
        if s.lower() in text_lower:
            failures.append(f"Response contains forbidden string: '{s}'")

    if expected_response.get("needs_clarification"):
        if "?" not in response_text:
            failures.append(
                "Expected agent to ask a clarifying question (response has no '?')"
            )

    return ScoreDetail("response", len(failures) == 0, failures)


# ---------------------------------------------------------------------------
# LLM-as-judge (hook)
# ---------------------------------------------------------------------------


def score_llm_judge(
    query: str,
    response_text: str,
    expected_response: dict,
    client: "Anthropic",
    model: str = "claude-haiku-4-5-20251001",
) -> ScoreDetail:
    """
    Use a lightweight Claude model to judge open-ended answer correctness.

    Only called when expected_response contains `judge: true` AND the caller
    passes --llm-judge flag. Uses Haiku by default to minimise cost.
    """
    criteria = (
        expected_response.get("judge_criteria")
        or "The response is accurate, helpful, and directly addresses the query."
    )
    prompt = _LLM_JUDGE_PROMPT.format(
        query=query, response=response_text, criteria=criteria
    )
    try:
        result = client.messages.create(
            model=model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        verdict_text = result.content[0].text.strip()
        first_line = verdict_text.splitlines()[0].strip().upper()
        passed = first_line.startswith("YES")
        return ScoreDetail(
            "llm_judge",
            passed,
            [f"Judge verdict: {verdict_text[:200]}"],
        )
    except Exception as exc:
        logger.warning("LLM judge failed: %s", exc)
        return ScoreDetail("llm_judge", False, [f"LLM judge error: {exc}"])


# ---------------------------------------------------------------------------
# Single-turn scoring
# ---------------------------------------------------------------------------


def score_turn(
    turn_input: str,
    expected: dict,
    actual_calls: list["ToolCall"],
    response_text: str,
    llm_judge_client: "Anthropic | None" = None,
) -> list[ScoreDetail]:
    """Score one conversation turn and return a list of ScoreDetails."""
    details: list[ScoreDetail] = []

    # Tool-call correctness
    if "tools" in expected:
        details.append(score_tools(expected["tools"], actual_calls))

    # Must-not-call constraint
    if expected.get("must_not_call"):
        details.append(score_must_not_call(expected["must_not_call"], actual_calls))

    # Rule-based response check
    exp_response = expected.get("response", {})
    if exp_response:
        details.append(score_response_rules(exp_response, response_text, actual_calls))

    # LLM-as-judge (only when enabled and requested)
    if exp_response.get("judge") and llm_judge_client is not None:
        details.append(
            score_llm_judge(turn_input, response_text, exp_response, llm_judge_client)
        )

    return details


# ---------------------------------------------------------------------------
# Aggregate a list of ScoreDetails into a CaseScore
# ---------------------------------------------------------------------------


def aggregate(
    case: dict,
    all_tools_called: list["ToolCall"],
    final_response: str,
    per_turn_details: list[list[ScoreDetail]],
    llm_judge_pending: bool = False,
) -> CaseScore:
    flat_details = [d for turn in per_turn_details for d in turn]
    all_passed = all(d.passed for d in flat_details)
    all_reasons = [r for d in flat_details for r in d.reasons]

    tool_detail = next((d for d in flat_details if d.dimension == "tool_calls"), None)
    resp_detail = next((d for d in flat_details if d.dimension == "response"), None)

    return CaseScore(
        case_id=case["id"],
        category=case["category"],
        passed=all_passed,
        tool_score=tool_detail.passed if tool_detail else True,
        response_score=resp_detail.passed if resp_detail else True,
        tools_called=[tc.name for tc in all_tools_called],
        response_text=final_response,
        details=flat_details,
        failure_reasons=all_reasons,
        llm_judge_pending=llm_judge_pending,
    )
