"""
Fan Gear Order Support — Eval Harness (Phase 3)

Runs the agent against every test case in test_cases.yaml, scores the results
with rule-based checks (+ optional LLM-as-judge for flagged cases), and writes
a structured JSON report.

Usage:
    # Full run (requires ANTHROPIC_API_KEY)
    python evals/run_evals.py

    # With options
    python evals/run_evals.py --output evals/results/run_001.json
    python evals/run_evals.py --category adversarial
    python evals/run_evals.py --cases tc_001,tc_005,tc_016
    python evals/run_evals.py --model claude-opus-4-7
    python evals/run_evals.py --system-prompt agent/system_prompt_v2.txt
    python evals/run_evals.py --llm-judge      # enable LLM scoring for judge-flagged cases
    python evals/run_evals.py --dry-run        # print cases without calling the API

    # Compare two runs
    python evals/run_evals.py --compare evals/results/run_001.json evals/results/run_002.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from agent.agent import OrderSupportAgent, TurnResult
from evals.scorers import CaseScore, aggregate, score_turn


def _make_agent(agent_type: str, model: str, system_prompt: str):
    """Instantiate the right agent class and inject the system prompt."""
    if agent_type == "langgraph":
        from langgraph_agent.agent import LangGraphAgent
        return LangGraphAgent(model=model, system_prompt=system_prompt)
    agent = OrderSupportAgent(model=model)
    agent.system = system_prompt
    return agent

logger = logging.getLogger(__name__)

CASES_PATH = Path(__file__).parent / "test_cases.yaml"
RESULTS_DIR = Path(__file__).parent / "results"


# ---------------------------------------------------------------------------
# Case running
# ---------------------------------------------------------------------------


def run_single_case(
    case: dict,
    model: str,
    system_prompt: str,
    llm_judge_client=None,
    agent_type: str = "sdk",
) -> CaseScore:
    """Run one test case (single or multi-turn) and return a scored CaseScore."""
    agent = _make_agent(agent_type, model, system_prompt)

    if case.get("multi_turn"):
        return _run_multi_turn(case, agent, llm_judge_client)
    else:
        return _run_single_turn(case, agent, llm_judge_client)


def _run_single_turn(case: dict, agent: OrderSupportAgent, llm_judge_client) -> CaseScore:
    result: TurnResult = agent.chat(case["input"])
    expected = case.get("expected", {})

    needs_judge = expected.get("response", {}).get("judge") and llm_judge_client is None

    details = score_turn(
        turn_input=case["input"],
        expected=expected,
        actual_calls=result.tool_calls,
        response_text=result.text,
        llm_judge_client=llm_judge_client,
    )

    return aggregate(
        case=case,
        all_tools_called=result.tool_calls,
        final_response=result.text,
        per_turn_details=[details],
        llm_judge_pending=bool(needs_judge),
    )


def _run_multi_turn(case: dict, agent: OrderSupportAgent, llm_judge_client) -> CaseScore:
    all_calls = []
    final_response = ""
    per_turn_details = []
    llm_judge_pending = False

    for turn in case["turns"]:
        result: TurnResult = agent.chat(turn["input"])
        all_calls.extend(result.tool_calls)
        final_response = result.text
        expected = turn.get("expected", {})

        if expected.get("response", {}).get("judge") and llm_judge_client is None:
            llm_judge_pending = True

        details = score_turn(
            turn_input=turn["input"],
            expected=expected,
            actual_calls=result.tool_calls,
            response_text=result.text,
            llm_judge_client=llm_judge_client,
        )
        per_turn_details.append(details)

    return aggregate(
        case=case,
        all_tools_called=all_calls,
        final_response=final_response,
        per_turn_details=per_turn_details,
        llm_judge_pending=llm_judge_pending,
    )


# ---------------------------------------------------------------------------
# Report building
# ---------------------------------------------------------------------------


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def build_report(
    scores: list[CaseScore],
    model: str,
    system_prompt_path: str,
    system_prompt_text: str,
    elapsed_seconds: float,
    agent_type: str = "sdk",
) -> dict[str, Any]:
    total = len(scores)
    passed = sum(1 for s in scores if s.passed)
    failed = total - passed

    # By category
    categories = sorted({s.category for s in scores})
    by_category = {}
    for cat in categories:
        cat_scores = [s for s in scores if s.category == cat]
        cat_pass = sum(1 for s in cat_scores if s.passed)
        by_category[cat] = {
            "total": len(cat_scores),
            "passed": cat_pass,
            "failed": len(cat_scores) - cat_pass,
            "accuracy_pct": _pct(cat_pass, len(cat_scores)),
        }

    # By metric
    tool_pass = sum(1 for s in scores if s.tool_score)
    resp_pass = sum(1 for s in scores if s.response_score)
    # Refusal accuracy: adversarial cases that passed
    adv = [s for s in scores if s.category == "adversarial"]
    # Clarification accuracy: ambiguous cases where agent asked a question
    # (approximated by ambiguous cases that passed)
    amb = [s for s in scores if s.category == "ambiguous"]
    # Hallucination rate: cases tagged with 'hallucination' in tags where
    # the agent called the expected tool (i.e., didn't fabricate an answer)
    # We approximate as: all scores where a not_found case was handled correctly

    failures = [
        {
            "id": s.case_id,
            "category": s.category,
            "input": "<multi-turn>" if not s.response_text else "",
            "tools_called": s.tools_called,
            "response_preview": s.response_text[:200],
            "failure_reasons": s.failure_reasons,
            "llm_judge_pending": s.llm_judge_pending,
        }
        for s in scores
        if not s.passed
    ]

    prompt_hash = hashlib.sha256(system_prompt_text.encode()).hexdigest()[:12]

    return {
        "run_id": f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "agent_type": agent_type,
        "system_prompt_path": str(system_prompt_path),
        "system_prompt_hash": prompt_hash,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "overall_accuracy_pct": _pct(passed, total),
        },
        "by_category": by_category,
        "by_metric": {
            "tool_call_accuracy_pct": _pct(tool_pass, total),
            "response_accuracy_pct": _pct(resp_pass, total),
            "refusal_accuracy_pct": _pct(
                sum(1 for s in adv if s.passed), len(adv)
            ) if adv else None,
            "ambiguous_accuracy_pct": _pct(
                sum(1 for s in amb if s.passed), len(amb)
            ) if amb else None,
        },
        "failures": failures,
        "all_results": [
            {
                "id": s.case_id,
                "category": s.category,
                "passed": s.passed,
                "tool_score": s.tool_score,
                "response_score": s.response_score,
                "tools_called": s.tools_called,
                "llm_judge_pending": s.llm_judge_pending,
                "failure_reasons": s.failure_reasons,
            }
            for s in scores
        ],
    }


# ---------------------------------------------------------------------------
# Console display
# ---------------------------------------------------------------------------


def print_report(report: dict) -> None:
    s = report["summary"]
    mc = report["by_metric"]
    width = 60

    print()
    print("=" * width)
    print(f"  Eval Run: {report['run_id']}")
    print(f"  Model:    {report['model']}")
    print(f"  Prompt:   {report['system_prompt_path']}  [{report['system_prompt_hash']}]")
    print(f"  Elapsed:  {report['elapsed_seconds']}s")
    print("=" * width)
    print(
        f"  Overall: {s['passed']}/{s['total']} passed  "
        f"({s['overall_accuracy_pct']}%)"
    )
    print()
    print("  By category:")
    for cat, stats in report["by_category"].items():
        bar = "█" * int(stats["accuracy_pct"] / 5)
        print(
            f"    {cat:<16} {stats['passed']:>2}/{stats['total']:<2}  "
            f"({stats['accuracy_pct']:>5.1f}%)  {bar}"
        )
    print()
    print("  By metric:")
    for metric, val in mc.items():
        if val is not None:
            print(f"    {metric:<32} {val:.1f}%")
    print()

    if report["failures"]:
        print(f"  Failures ({len(report['failures'])}):")
        for f in report["failures"]:
            tag = " [judge pending]" if f["llm_judge_pending"] else ""
            print(f"    [FAIL] {f['id']} ({f['category']}){tag}")
            for reason in f["failure_reasons"]:
                print(f"           → {reason}")
    else:
        print("  No failures!")
    print("=" * width)
    print()


# ---------------------------------------------------------------------------
# Comparison mode
# ---------------------------------------------------------------------------


def compare_runs(path_a: str, path_b: str) -> None:
    with open(path_a) as f:
        run_a = json.load(f)
    with open(path_b) as f:
        run_b = json.load(f)

    def _label(r: dict) -> str:
        return f"{r['run_id']}  [{r['system_prompt_hash']}]"

    print()
    print("=" * 70)
    print(f"  Comparing runs")
    print(f"  A: {_label(run_a)}")
    print(f"  B: {_label(run_b)}")
    print("=" * 70)

    # Overall
    a_acc = run_a["summary"]["overall_accuracy_pct"]
    b_acc = run_b["summary"]["overall_accuracy_pct"]
    delta = b_acc - a_acc
    sign = "+" if delta >= 0 else ""
    print(f"\n  Overall accuracy:  A={a_acc:.1f}%  B={b_acc:.1f}%  Δ={sign}{delta:.1f}%")

    # By category
    print("\n  By category:")
    cats = sorted(set(run_a["by_category"]) | set(run_b["by_category"]))
    for cat in cats:
        a_stat = run_a["by_category"].get(cat, {})
        b_stat = run_b["by_category"].get(cat, {})
        a_pct = a_stat.get("accuracy_pct", 0)
        b_pct = b_stat.get("accuracy_pct", 0)
        d = b_pct - a_pct
        sign = "+" if d >= 0 else ""
        print(f"    {cat:<16} A={a_pct:>5.1f}%  B={b_pct:>5.1f}%  Δ={sign}{d:.1f}%")

    # Cases that changed
    a_results = {r["id"]: r["passed"] for r in run_a.get("all_results", [])}
    b_results = {r["id"]: r["passed"] for r in run_b.get("all_results", [])}

    regressions = [k for k in a_results if a_results.get(k) and not b_results.get(k)]
    improvements = [k for k in a_results if not a_results.get(k) and b_results.get(k)]

    if improvements:
        print(f"\n  Improvements ({len(improvements)}):  {improvements}")
    if regressions:
        print(f"\n  Regressions  ({len(regressions)}):  {regressions}")
    if not improvements and not regressions:
        print("\n  No case-level changes between runs.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Fan Gear Support Agent — Eval Harness")
    parser.add_argument("--output", default=None, help="Path to write JSON report")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Model to evaluate")
    parser.add_argument("--agent-type", default="sdk", choices=["sdk", "langgraph"],
                        help="Agent implementation to evaluate (default: sdk)")
    parser.add_argument("--system-prompt", default=None,
                        help="Path to system prompt file (default: agent/system_prompt.txt)")
    parser.add_argument("--category", default=None,
                        help="Run only cases in this category")
    parser.add_argument("--cases", default=None,
                        help="Comma-separated list of case IDs to run")
    parser.add_argument("--llm-judge", action="store_true",
                        help="Enable LLM-as-judge for cases flagged with judge:true")
    parser.add_argument("--dry-run", action="store_true",
                        help="List cases without running the agent")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"),
                        help="Compare two JSON result files")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    # Load cases
    with open(CASES_PATH, encoding="utf-8") as f:
        all_cases: list[dict] = yaml.safe_load(f)

    # Filter
    cases = all_cases
    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.cases:
        ids = {x.strip() for x in args.cases.split(",")}
        cases = [c for c in cases if c["id"] in ids]

    if not cases:
        print(f"No cases matched the filters. Available: {[c['id'] for c in all_cases]}")
        sys.exit(1)

    # Load system prompt
    prompt_path = Path(args.system_prompt) if args.system_prompt else ROOT / "agent" / "system_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()

    if args.dry_run:
        print(f"Dry run — {len(cases)} cases would be evaluated:")
        for c in cases:
            multi = " [multi]" if c.get("multi_turn") else ""
            print(f"  {c['id']}  ({c['category']}){multi}  — {c['description']}")
        return

    # LLM judge client
    llm_judge_client = None
    if args.llm_judge:
        from anthropic import Anthropic
        llm_judge_client = Anthropic()
        print(f"LLM-as-judge enabled (model: claude-haiku-4-5-20251001)")

    print(f"\nRunning {len(cases)} eval cases  |  model={args.model}  |  agent={args.agent_type}  |  prompt={prompt_path.name}")
    print(f"{'ID':<12} {'Category':<18} {'Result'}")
    print("-" * 50)

    scores: list[CaseScore] = []
    start = time.monotonic()

    for i, case in enumerate(cases, 1):
        prefix = f"[{i:>2}/{len(cases)}] {case['id']:<12} {case['category']:<18}"
        print(f"{prefix} ...", end="", flush=True)

        t0 = time.monotonic()
        try:
            score = run_single_case(case, args.model, system_prompt, llm_judge_client, args.agent_type)
        except Exception as exc:
            print(f"\r{prefix} ERROR: {exc}")
            # Record as failure
            from evals.scorers import CaseScore
            score = CaseScore(
                case_id=case["id"],
                category=case["category"],
                passed=False,
                tool_score=False,
                response_score=False,
                tools_called=[],
                response_text="",
                failure_reasons=[f"Exception: {exc}"],
            )

        elapsed = time.monotonic() - t0
        status = "PASS" if score.passed else "FAIL"
        judge_tag = " [judge]" if score.llm_judge_pending else ""
        print(f"\r{prefix} {status}  ({elapsed:.1f}s){judge_tag}")

        scores.append(score)

    total_elapsed = time.monotonic() - start
    report = build_report(scores, args.model, prompt_path, system_prompt, total_elapsed, args.agent_type)

    # Write report
    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = Path(args.output) if args.output else (
        RESULTS_DIR / f"{report['run_id']}.json"
    )
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_report(report)
    print(f"Report saved: {output_path}")


if __name__ == "__main__":
    main()
