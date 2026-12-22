"""Evaluation runner for FinSight across 32 representative queries.

Supports:
- `--mode offline`: Uses deterministic scripted tool selection + real local RAG
  (FAISS + all-MiniLM-L6-v2), real local news corpus, real deterministic
  calculator, and real mandatory verification node ($0 API cost).
- `--mode live`: Uses the real Gemini LLM + live yfinance/RAG/news pipeline
  (use `--limit N` to stay well within Google AI Studio free-tier daily limits).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage

from agents.orchestrator import verify_gemini_model
from agents.workflow import run_finsight_query


def _mock_fin_data_for_eval(tickers, periods=3, include_price_history=True):
    companies = {}
    for raw_t in tickers:
        tk = raw_t.upper()
        if "INVALID" in tk or "NOTREAL" in tk:
            companies[tk] = {"ticker": tk, "valid": False, "error": f"Ticker '{tk}' not found."}
            continue
        p_end = "2026-09-26" if tk == "AAPL" else ("2026-06-30" if tk == "MSFT" else ("2026-01-25" if tk == "NVDA" else "2025-12-31"))
        p_prev = "2025-09-27" if tk == "AAPL" else ("2025-06-30" if tk == "MSFT" else ("2025-01-26" if tk == "NVDA" else "2024-12-31"))
        companies[tk] = {
            "ticker": tk,
            "valid": True,
            "currency": "USD",
            "profile": {"company_name": f"{tk} Corp", "market_cap": 2_000_000_000_000},
            "reporting_periods": [p_end, p_prev],
            "statements_by_period": {
                p_end: {
                    "revenue": 400_000_000_000.0,
                    "gross_profit": 185_000_000_000.0,
                    "operating_income": 120_000_000_000.0,
                    "net_income": 100_000_000_000.0,
                    "interest_expense": 3_000_000_000.0,
                    "total_assets": 360_000_000_000.0,
                    "current_assets": 140_000_000_000.0,
                    "current_liabilities": 120_000_000_000.0,
                    "total_debt": 95_000_000_000.0,
                    "cash_and_equivalents": 65_000_000_000.0,
                    "shareholder_equity": 75_000_000_000.0,
                    "operating_cash_flow": 115_000_000_000.0,
                    "capital_expenditures": -10_000_000_000.0,
                    "debt_repayment": None,
                },
                p_prev: {
                    "revenue": 360_000_000_000.0,
                    "gross_profit": 160_000_000_000.0,
                    "operating_income": 105_000_000_000.0,
                    "net_income": 88_000_000_000.0,
                    "interest_expense": 3_200_000_000.0,
                    "total_assets": 340_000_000_000.0,
                    "current_assets": 130_000_000_000.0,
                    "current_liabilities": 115_000_000_000.0,
                    "total_debt": 100_000_000_000.0,
                    "cash_and_equivalents": 60_000_000_000.0,
                    "shareholder_equity": 70_000_000_000.0,
                    "operating_cash_flow": 102_000_000_000.0,
                    "capital_expenditures": -9_000_000_000.0,
                    "debt_repayment": None,
                },
            },
            "source_url": f"https://finance.yahoo.com/quote/{tk}/financials",
        }
    return {
        "status": "ok" if any(c.get("valid") for c in companies.values()) else "error",
        "valid_tickers": [t for t, c in companies.items() if c.get("valid")],
        "invalid_tickers": [t for t, c in companies.items() if not c.get("valid")],
        "companies": companies,
    }


class OfflineEvalLLM:
    """Deterministic scripted LLM that selects expected tools to benchmark the real pipeline."""

    def __init__(self, q_item: Dict[str, Any], _shared: Dict[str, int] | None = None, _bound: bool = False) -> None:
        self.q_item = q_item
        self._shared = _shared if _shared is not None else {"step": 0}
        self._is_tool_bound = _bound

    def bind_tools(self, tools: Any) -> "OfflineEvalLLM":
        return OfflineEvalLLM(self.q_item, _shared=self._shared, _bound=True)

    def invoke(self, messages: Any) -> AIMessage:
        if not self._is_tool_bound:
            return AIMessage(content=f"Completed grounded synthesis for {self.q_item['id']}.")
        self._shared["step"] += 1
        exp_tools = self.q_item.get("expected_tools", [])
        tickers = self.q_item.get("expected_tickers", [])
        if self._shared["step"] == 1 and exp_tools:
            calls = []
            for idx, t_name in enumerate(exp_tools):
                if t_name == "financial_data":
                    calls.append({"name": "financial_data", "args": {"tickers": tickers}, "id": f"c{idx}"})
                elif t_name == "financial_calculator":
                    calls.append({"name": "financial_calculator", "args": {"tickers": tickers}, "id": f"c{idx}"})
                elif t_name == "document_retrieval":
                    calls.append({
                        "name": "document_retrieval",
                        "args": {"query": self.q_item["query"], "ticker": tickers[0] if tickers else None},
                        "id": f"c{idx}",
                    })
                elif t_name == "news_research":
                    calls.append({
                        "name": "news_research",
                        "args": {"query": self.q_item["query"], "tickers": tickers},
                        "id": f"c{idx}",
                    })
            return AIMessage(content="", tool_calls=calls)
        return AIMessage(content=f"Completed grounded synthesis for {self.q_item['id']}.")


def evaluate(mode: str = "offline", limit: int | None = None) -> Dict[str, Any]:
    queries_path = PROJECT_ROOT / "evaluation" / "test_queries.json"
    queries: List[Dict[str, Any]] = json.loads(queries_path.read_text(encoding="utf-8"))
    if limit:
        queries = queries[:limit]

    if mode == "live":
        chk = verify_gemini_model()
        if not chk.get("available"):
            raise RuntimeError(f"Cannot run live evaluation: {chk.get('error')}")

    results: List[Dict[str, Any]] = []
    latencies: List[float] = []
    total_in_tok = 0
    total_out_tok = 0
    total_cost = 0.0

    for item in queries:
        t0 = time.perf_counter()
        try:
            if mode == "offline":
                eval_llm = OfflineEvalLLM(item)
                with patch("agents.orchestrator.run_financial_data_tool", side_effect=_mock_fin_data_for_eval):
                    state = run_finsight_query(
                        user_query=item["query"],
                        prior_tickers=item.get("prior_tickers", []),
                        llm_factory=lambda llm=eval_llm: llm,
                    )
            else:
                state = run_finsight_query(
                    user_query=item["query"],
                    prior_tickers=item.get("prior_tickers", []),
                )
                time.sleep(2.5)  # Respect free-tier RPM limits
        except Exception as exc:
            dur_ms = round((time.perf_counter() - t0) * 1000, 1)
            latencies.append(dur_ms)
            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "passed": False,
                    "error": str(exc)[:300],
                    "tool_match": False,
                    "invoked_tools": [],
                    "expected_tools": list(item.get("expected_tools", [])),
                    "verification_passed": False,
                    "verification_expected": item.get("requires_verification_pass"),
                    "verification_match": False,
                    "citations_ok": False,
                    "rag_ok": False,
                    "post_synthesis_audit": {},
                    "latency_ms": dur_ms,
                    "tokens": {},
                }
            )
            print(f"[{item['id']}] ERROR: {str(exc)[:140]}")
            continue

        dur_ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies.append(dur_ms)

        invoked_tools = [t["tool"] for t in state.get("tool_calls_log", []) if t.get("status") == "ok"]
        expected_tools = set(item.get("expected_tools", []))
        tool_match = expected_tools.issubset(set(invoked_tools)) if expected_tools else (len(invoked_tools) == 0)

        ver = state.get("verification_status", {}) or {}
        ver_match = ver.get("passed", False) == item.get("requires_verification_pass", True)

        # Citation check: all retrieved source_references have valid id & title/url
        refs = state.get("source_references", []) or []
        citations_ok = all(bool(r.get("id") and r.get("title")) for r in refs)

        # RAG insufficient-evidence check
        if item.get("expect_insufficient_rag"):
            rag_ok = len(state.get("document_evidence", [])) == 0
        else:
            rag_ok = True

        tok = state.get("token_usage", {}) or {}
        total_in_tok += int(tok.get("input_tokens", 0))
        total_out_tok += int(tok.get("output_tokens", 0))
        total_cost += float(tok.get("estimated_cost_usd", 0.0))

        passed_case = tool_match and citations_ok and rag_ok and bool(state.get("final_response"))
        post_audit = ver.get("post_synthesis_audit") or {}
        if mode == "live":
            print(
                f"[{item['id']}] tool_match={tool_match} ver={ver.get('passed')} "
                f"cit_ok={post_audit.get('citations_verified')} num_ok={post_audit.get('numbers_verified')} "
                f"unmatched={post_audit.get('unmatched_numbers')} dur={dur_ms}ms"
            )
        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "passed": passed_case,
                "tool_match": tool_match,
                "invoked_tools": invoked_tools,
                "expected_tools": list(expected_tools),
                "verification_passed": ver.get("passed"),
                "verification_expected": item.get("requires_verification_pass"),
                "verification_match": ver_match,
                "citations_ok": citations_ok,
                "rag_ok": rag_ok,
                "post_synthesis_audit": post_audit,
                "latency_ms": dur_ms,
                "tokens": tok,
            }
        )

    n = len(results)
    summary = {
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_queries": n,
        "task_completion_rate": round(sum(1 for r in results if r["passed"]) / max(1, n), 4),
        "tool_selection_accuracy": round(sum(1 for r in results if r["tool_match"]) / max(1, n), 4),
        "verification_alignment_rate": round(sum(1 for r in results if r["verification_match"]) / max(1, n), 4),
        "citation_correctness_rate": round(sum(1 for r in results if r["citations_ok"]) / max(1, n), 4),
        "post_synthesis_citations_verified_rate": round(
            sum(1 for r in results if (r.get("post_synthesis_audit") or {}).get("citations_verified")) / max(1, n), 4
        ),
        "post_synthesis_numbers_verified_rate": round(
            sum(1 for r in results if (r.get("post_synthesis_audit") or {}).get("numbers_verified")) / max(1, n), 4
        ),
        "avg_latency_ms": round(sum(latencies) / max(1, n), 1),
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "estimated_paid_cost_usd": round(total_cost, 6),
        "actual_free_tier_cost_usd": 0.0,
        "results": results,
    }

    out_dir = PROJECT_ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eval_{mode}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"Saved detailed results to: {out_file}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FinSight evaluation suite.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    evaluate(mode=args.mode, limit=args.limit)
