"""Run 6 real live Gemini end-to-end queries covering all 5 required scenarios:
1. Financial calculations (AAPL margins)
2. Document retrieval (AAPL 10-K supply chain risks)
3. News research (AMZN AI spending & nuclear energy news)
4. Company comparison (AAPL vs MSFT profitability, liquidity & debt risk)
5-6. Conversational follow-up chain (MSFT debt -> follow-up "Compare that with Apple")
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.orchestrator import verify_gemini_model
from agents.workflow import run_finsight_query
from config import settings


LIVE_SCENARIOS = [
    {
        "id": "L1_financial_calc",
        "category": "financial_calculation",
        "query": "Calculate Apple's gross profit margin, operating margin, and net profit margin.",
        "expected_tools": ["financial_data", "financial_calculator"],
    },
    {
        "id": "L2_doc_retrieval",
        "category": "document_retrieval",
        "query": "What supply chain and international manufacturing risks does Apple disclose in its 10-K?",
        "expected_tools": ["document_retrieval"],
    },
    {
        "id": "L3_news_research",
        "category": "news_research",
        "query": "What recent news developments affect Amazon's AI spending and energy agreements?",
        "expected_tools": ["news_research"],
    },
    {
        "id": "L4_company_comparison",
        "category": "company_comparison",
        "query": "Compare Apple and Microsoft based on profitability, liquidity and debt risk over the past three years.",
        "expected_tools": ["financial_data", "financial_calculator"],
    },
    {
        "id": "L5a_followup_base",
        "category": "conversational_followup_turn1",
        "query": "Analyse Microsoft's debt over the past three years.",
        "expected_tools": ["financial_data", "financial_calculator"],
    },
    {
        "id": "L5b_followup_turn2",
        "category": "conversational_followup_turn2",
        "query": "Compare that with Apple.",
        "use_prior_from": "L5a_followup_base",
        "expected_tools": ["financial_data", "financial_calculator"],
    },
]


def main() -> None:
    chk = verify_gemini_model()
    print("Model check:", json.dumps(chk))
    if not chk.get("available"):
        raise RuntimeError(chk.get("error"))

    results: List[Dict[str, Any]] = []
    history: List[Dict[str, str]] = []
    prior_tickers: List[str] = []

    for sc in LIVE_SCENARIOS:
        print(f"\n--- Running {sc['id']} ({sc['category']}) ---")
        use_prior = sc.get("use_prior_from") is not None
        t0 = time.perf_counter()
        state = run_finsight_query(
            user_query=sc["query"],
            session_id="live_eval_session",
            conversation_history=history if use_prior else [],
            prior_tickers=prior_tickers if use_prior else [],
        )
        dur_ms = round((time.perf_counter() - t0) * 1000, 1)

        if sc["id"] == "L5a_followup_base":
            history = [
                {"role": "user", "content": sc["query"]},
                {"role": "assistant", "content": state.get("final_response", "")[:800]},
            ]
            prior_tickers = state.get("identified_companies", [])

        invoked = [t["tool"] for t in state.get("tool_calls_log", []) if t.get("status") == "ok"]
        ver = state.get("verification_status", {}) or {}
        audit = ver.get("post_synthesis_audit", {}) or {}
        tok = state.get("token_usage", {}) or {}
        exp_set = set(sc["expected_tools"])
        tool_match = exp_set.issubset(set(invoked))

        rec = {
            "id": sc["id"],
            "category": sc["category"],
            "query": sc["query"],
            "identified_companies": state.get("identified_companies", []),
            "invoked_tools": invoked,
            "expected_tools": sc["expected_tools"],
            "tool_match": tool_match,
            "verification_passed": ver.get("passed"),
            "post_synthesis_audit": audit,
            "retry_count": state.get("retry_count", 0),
            "source_references_count": len(state.get("source_references", [])),
            "latency_ms": dur_ms,
            "token_usage": tok,
            "response_preview": (state.get("final_response", "") or "")[:350],
        }
        results.append(rec)
        print(
            f"  companies={rec['identified_companies']} invoked={invoked} tool_match={tool_match} "
            f"ver_passed={rec['verification_passed']} audit={audit} latency={dur_ms}ms "
            f"tokens={tok.get('input_tokens', 0)}/{tok.get('output_tokens', 0)}"
        )
        time.sleep(2.0)

    n = len(results)
    summary = {
        "mode": "live",
        "model": settings.gemini_model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_queries": n,
        "tool_selection_accuracy": round(sum(1 for r in results if r["tool_match"]) / n, 4),
        "verification_pass_rate": round(sum(1 for r in results if r["verification_passed"]) / n, 4),
        "citations_verified_rate": round(sum(1 for r in results if (r["post_synthesis_audit"] or {}).get("citations_verified")) / n, 4),
        "numbers_verified_rate": round(sum(1 for r in results if (r["post_synthesis_audit"] or {}).get("numbers_verified")) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 1),
        "total_input_tokens": sum((r["token_usage"] or {}).get("input_tokens", 0) for r in results),
        "total_output_tokens": sum((r["token_usage"] or {}).get("output_tokens", 0) for r in results),
        "actual_free_tier_cost_usd": 0.0,
        "results": results,
    }
    out_path = PROJECT_ROOT / "evaluation" / "results" / "eval_live_core_scenarios.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Live Suite Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
