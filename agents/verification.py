"""Mandatory deterministic verification node for FinSight.

Executes BEFORE final response generation on every workflow run. Cannot be
bypassed by the LLM. Uses deterministic Python checks to validate:
1. Data availability & invalid ticker handling.
2. Calculation integrity (re-verifying computed ratios against raw inputs).
3. Fiscal reporting period alignment across compared companies.
4. Currency & unit compatibility.
5. Citation traceability & RAG confidence gating.
6. Workflow completeness (routing back for targeted retries up to MAX_RETRIES).
"""

from __future__ import annotations

from typing import Any, Dict, List

from config import settings
from tools.financial_calculator import calculate_company_metrics


def _reverify_calculations(
    financial_data: Dict[str, Dict[str, Any]],
    calculated_metrics: Dict[str, Any],
) -> List[str]:
    """Deterministically recompute metrics from raw `financial_data` and compare."""
    issues: List[str] = []
    calc_companies = calculated_metrics.get("companies", {})
    for ticker, calc_entry in calc_companies.items():
        if not calc_entry.get("valid"):
            continue
        raw_entry = financial_data.get(ticker)
        if not raw_entry or not raw_entry.get("valid"):
            issues.append(f"Calculated metrics exist for {ticker}, but raw financial_data is missing or invalid.")
            continue
        recomputed = calculate_company_metrics(raw_entry)
        for period, m_dict in calc_entry.get("metrics_by_period", {}).items():
            re_m_dict = recomputed.get("metrics_by_period", {}).get(period, {})
            for m_name, m_obj in m_dict.items():
                val = m_obj.get("value")
                re_val = re_m_dict.get(m_name, {}).get("value")
                if val is None and re_val is None:
                    continue
                if val is None or re_val is None or abs(float(val) - float(re_val)) > 1e-3:
                    issues.append(
                        f"Calculation mismatch for {ticker} {period} {m_name}: stored={val}, recomputed={re_val}."
                    )
    return issues


def run_verification_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Mandatory LangGraph verification node."""
    intent = state.get("analysis_intent", "general")
    identified = state.get("identified_companies", [])
    financial_data = state.get("financial_data", {}) or {}
    calculated_metrics = state.get("calculated_metrics", {}) or {}
    doc_evidence = state.get("document_evidence", []) or []
    news_evidence = state.get("news_evidence", []) or []
    source_refs = state.get("source_references", []) or []
    retry_count = int(state.get("retry_count", 0))
    errors = list(state.get("errors", []) or [])

    checks: List[Dict[str, Any]] = []
    unresolved_flags: List[str] = []
    retry_reasons: List[str] = []

    # 1. Availability & invalid ticker check
    invalid_tickers = [t for t, d in financial_data.items() if not d.get("valid")]
    if invalid_tickers:
        checks.append({"check": "ticker_availability", "passed": False, "detail": f"Unavailable/invalid tickers: {invalid_tickers}"})
        unresolved_flags.append(f"No valid financial data retrieved for: {', '.join(invalid_tickers)}.")
    else:
        checks.append({"check": "ticker_availability", "passed": True, "detail": "All retrieved tickers valid (or none requested)."})

    # 2. Completeness check: if financial_data was fetched for a ratio/comparison/risk query,
    # ensure financial_calculator also ran.
    valid_fin_tickers = [t for t, d in financial_data.items() if d.get("valid")]
    calc_companies = calculated_metrics.get("companies", {})
    missing_calc = [t for t in valid_fin_tickers if t not in calc_companies]
    needs_calc = intent in ("ratio", "comparison", "risk", "multi_step", "financial_analysis")
    if valid_fin_tickers and needs_calc and missing_calc:
        checks.append({"check": "calculation_completeness", "passed": False, "detail": f"Missing deterministic calculations for {missing_calc}"})
        retry_reasons.append(f"Run `financial_calculator` for tickers: {', '.join(missing_calc)}.")
    else:
        checks.append({"check": "calculation_completeness", "passed": True, "detail": "Required calculations present."})

    # 3. Deterministic calculation integrity check
    calc_issues = _reverify_calculations(financial_data, calculated_metrics)
    if calc_issues:
        checks.append({"check": "calculation_integrity", "passed": False, "detail": "; ".join(calc_issues[:3])})
        retry_reasons.append("Re-run `financial_calculator` due to arithmetic verification mismatch.")
        unresolved_flags.extend(calc_issues)
    else:
        checks.append({"check": "calculation_integrity", "passed": True, "detail": "All calculated metrics match deterministic recomputation."})

    # 4. Period alignment & currency compatibility
    compat_warnings = calculated_metrics.get("compatibility_warnings", [])
    if compat_warnings:
        checks.append({"check": "period_and_currency_alignment", "passed": True, "detail": " | ".join(compat_warnings)})
        unresolved_flags.extend(compat_warnings)
    else:
        checks.append({"check": "period_and_currency_alignment", "passed": True, "detail": "Periods and currencies compatible."})

    # 5. Citation traceability & RAG confidence check
    ref_ids = {r.get("id") for r in source_refs if r.get("id")}
    bad_docs = [
        d for d in doc_evidence
        if d.get("similarity_score", 0.0) < settings.retrieval_confidence_threshold
        or (d.get("chunk_id") and d.get("chunk_id") not in ref_ids)
    ]
    if bad_docs:
        checks.append({"check": "citation_traceability", "passed": False, "detail": f"{len(bad_docs)} document passage(s) failed confidence or citation traceability."})
        unresolved_flags.append("Low-confidence or untraceable document passages were excluded.")
    else:
        checks.append({"check": "citation_traceability", "passed": True, "detail": f"Verified {len(source_refs)} source reference(s)."})

    # 6. Out-of-scope / empty-evidence check
    if intent != "out_of_scope" and identified and not (financial_data or doc_evidence or news_evidence):
        checks.append({"check": "evidence_retrieved", "passed": False, "detail": "No evidence retrieved for identified companies."})
        retry_reasons.append(f"Retrieve data via `financial_data` or `document_retrieval` for {identified}.")
    else:
        checks.append({"check": "evidence_retrieved", "passed": True, "detail": "Evidence check satisfied."})

    if errors:
        unresolved_flags.extend(errors)

    can_retry = bool(retry_reasons) and (retry_count < settings.max_retries)
    passed = not bool(retry_reasons) and not bool(invalid_tickers) and not bool(calc_issues)

    verification_status = {
        "passed": passed,
        "needs_retry": can_retry,
        "retry_guidance": " ".join(retry_reasons) if can_retry else "",
        "checks": checks,
        "unresolved_flags": list(dict.fromkeys(unresolved_flags)),
        "checked_sources_count": len(source_refs),
        "checked_news_count": len(news_evidence),
    }

    return {
        "verification_status": verification_status,
        "retry_count": retry_count + (1 if can_retry else 0),
    }
