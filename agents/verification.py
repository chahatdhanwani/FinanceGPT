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

import re
from typing import Any, Dict, List, Set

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
    tool_names_ran = {t.get("tool") for t in (state.get("tool_calls_log") or [])}

    if intent in ("general_concept", "out_of_scope") and not (financial_data or doc_evidence or news_evidence):
        return {
            "verification_status": {
                "status": "not_applicable",
                "passed": True,
                "needs_retry": False,
                "retry_guidance": "",
                "checks": [
                    {
                        "check": "intent_scope",
                        "passed": True,
                        "detail": f"Verification not applicable for {intent} query (no external company data required).",
                    }
                ],
                "unresolved_flags": [],
                "checked_sources_count": 0,
                "checked_news_count": 0,
            },
            "retry_count": retry_count,
        }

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
    needs_calc = intent in ("ratio", "comparison", "risk", "multi_step")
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
    is_scoped = state.get("scope_mode") == "selected" or bool(state.get("uploaded_only"))
    ref_ids = {r.get("id") for r in source_refs if r.get("id")}
    bad_docs = [
        d for d in doc_evidence
        if (not is_scoped and d.get("similarity_score", 0.0) < settings.retrieval_confidence_threshold)
        or (d.get("chunk_id") and d.get("chunk_id") not in ref_ids)
    ]
    if bad_docs:
        checks.append({"check": "citation_traceability", "passed": False, "detail": f"{len(bad_docs)} document passage(s) failed confidence or citation traceability."})
        unresolved_flags.append("Low-confidence or untraceable document passages were excluded.")
    else:
        checks.append({"check": "citation_traceability", "passed": True, "detail": f"Verified {len(source_refs)} source reference(s)."})

    # 6. Selected-source / out-of-scope / empty-evidence check:
    insufficient_evidence = False
    selected_sources = state.get("selected_sources") or []
    if state.get("scope_mode") == "selected" and selected_sources:
        has_sel_articles = any(s.get("doc_type") == "news_article" for s in selected_sources)
        has_sel_pdfs = any(s.get("doc_type") != "news_article" for s in selected_sources)
        missing_tools = []
        if has_sel_articles and not news_evidence:
            if "news_research" in tool_names_ran:
                insufficient_evidence = True
            else:
                missing_tools.append("news_research")
        if has_sel_pdfs and not doc_evidence:
            if "document_retrieval" in tool_names_ran:
                insufficient_evidence = True
            else:
                missing_tools.append("document_retrieval")

        if missing_tools:
            checks.append({"check": "evidence_retrieved", "passed": False, "detail": f"Selected sources were not retrieved via {missing_tools}."})
            retry_reasons.append(f"Retrieve the selected sources using {', '.join(missing_tools)} before answering.")
        elif insufficient_evidence:
            checks.append({"check": "evidence_retrieved", "passed": False, "detail": "Selected source retrieval returned no usable evidence."})
        else:
            checks.append({"check": "evidence_retrieved", "passed": True, "detail": "All selected source types retrieved."})
    elif intent not in ("out_of_scope", "general_concept", "company_lookup") and identified and not (financial_data or doc_evidence or news_evidence):
        if "document_retrieval" in tool_names_ran or "news_research" in tool_names_ran:
            insufficient_evidence = True
            checks.append({"check": "evidence_retrieved", "passed": True, "detail": "Retrieval ran but found no matching evidence (insufficient evidence)."})
        else:
            checks.append({"check": "evidence_retrieved", "passed": False, "detail": "No evidence retrieved for identified companies."})
            retry_reasons.append(f"Retrieve data via `financial_data` or `document_retrieval` for {identified}.")
    else:
        checks.append({"check": "evidence_retrieved", "passed": True, "detail": "Evidence check satisfied."})

    if errors:
        unresolved_flags.extend(errors)

    can_retry = bool(retry_reasons) and (retry_count < settings.max_retries)
    passed = not bool(retry_reasons) and not bool(invalid_tickers) and not bool(calc_issues) and not (state.get("scope_mode") == "selected" and insufficient_evidence)
    if insufficient_evidence:
        status_label = "insufficient_evidence"
    elif passed and not unresolved_flags:
        status_label = "passed"
    elif passed:
        status_label = "passed_with_caveats"
    else:
        status_label = "failed"

    verification_status = {
        "status": status_label,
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


def _collect_verified_numbers(state: Dict[str, Any]) -> Set[float]:
    """Collect all numerical values present in verified tool outputs (including scaled M/B/T & % forms)."""
    nums: Set[float] = set()

    def _add_val(v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        try:
            f = float(v)
        except (TypeError, ValueError):
            return
        for candidate in (f, abs(f)):
            nums.add(candidate)
            # Allow scaled representations (thousands, millions, billions, trillions) and percentage (x100)
            for scale in (1e3, 1e6, 1e9, 1e12):
                nums.add(candidate / scale)
            nums.add(candidate * 100.0)

    for cdata in (state.get("financial_data") or {}).values():
        if not isinstance(cdata, dict):
            continue
        prof = cdata.get("profile") or {}
        for k in ("market_cap", "current_price", "shares_outstanding"):
            _add_val(prof.get(k))
        for row in (cdata.get("statements_by_period") or {}).values():
            for v in (row or {}).values():
                _add_val(v)

    for c_res in ((state.get("calculated_metrics") or {}).get("companies") or {}).values():
        if not isinstance(c_res, dict):
            continue
        for p_metrics in (c_res.get("metrics_by_period") or {}).values():
            for m_obj in (p_metrics or {}).values():
                _add_val(m_obj.get("value"))
        for t_obj in (c_res.get("trends") or {}).values():
            if isinstance(t_obj, dict):
                for k in ("value", "start_value", "end_value", "delta"):
                    _add_val(t_obj.get(k))
        for r_obj in c_res.get("risk_indicators") or []:
            if isinstance(r_obj, dict):
                _add_val(r_obj.get("observed_value"))
                _add_val(r_obj.get("threshold"))

    # Also collect numbers appearing inside retrieved document/news snippets
    for d in state.get("document_evidence") or []:
        _add_val(d.get("pdf_page_number"))
        for m in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", d.get("text", "")):
            _add_val(m.replace(",", ""))
    for n in state.get("news_evidence") or []:
        for m in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", (n.get("title", "") + " " + n.get("snippet", ""))):
            _add_val(m.replace(",", ""))

    return nums


def audit_final_response(response_text: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """Check URLs and numerical figures in the final LLM response against verified tool outputs."""
    text = response_text or ""
    intent = state.get("analysis_intent", "")
    has_data = bool(
        state.get("financial_data")
        or state.get("calculated_metrics")
        or state.get("document_evidence")
        or state.get("news_evidence")
    )
    if intent in ("general_concept", "out_of_scope") and not has_data:
        return {
            "citations_verified": True,
            "unmatched_urls": [],
            "numbers_verified": True,
            "unmatched_numbers": [],
            "audit_status": "not_applicable",
        }

    refs = state.get("source_references") or []
    allowed_urls = {str(r.get("source_url", "")).rstrip("/") for r in refs if r.get("source_url")}

    raw_urls = re.findall(r"https?://[^\s<>\]\)`'\"]+", text)
    unmatched_urls = []
    for raw_u in raw_urls:
        cand = raw_u.rstrip(",;:]`'\"")
        if cand.rstrip("/") in allowed_urls:
            continue
        cand_clean = cand.rstrip(").")
        if cand_clean.rstrip("/") in allowed_urls:
            continue
        unmatched_urls.append(cand_clean)

    # Strip URLs, PDF filenames (e.g. AAPL_10-K_2026-09-26.pdf), 24/7 brand strings, ISO dates, and Month-Day dates
    cleaned_text = re.sub(r"https?://[^\s<>\]\)`'\"]+", " ", text)
    cleaned_text = re.sub(r"\b[A-Za-z0-9_.-]+\.pdf\b", " ", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"\b24\s*/\s*7\b", " ", cleaned_text)
    cleaned_text = re.sub(r"(?<![0-9])\d{4}-\d{2}-\d{2}(?![0-9])", " ", cleaned_text)
    cleaned_text = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?\b",
        " ",
        cleaned_text,
        flags=re.IGNORECASE,
    )

    verified_nums = _collect_verified_numbers(state)
    # Extract numbers with decimal points, %, or >= 15 (skipping years 1990-2035 and small list ordinals)
    raw_matches = re.findall(r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)(?=%|\s*[BMKTbmkt]\b|x\b|\b)", cleaned_text)
    unmatched_numbers: List[str] = []
    for tok in raw_matches:
        try:
            val = float(tok.replace(",", ""))
        except ValueError:
            continue
        if val in (10.0,) or (1990 <= val <= 2035 and "." not in tok):
            continue
        if "." not in tok and val < 15:
            continue
        if not verified_nums:
            unmatched_numbers.append(tok)
            continue
        # Match within 2% relative tolerance (or 0.05 absolute) for display rounding (e.g., 46.2% vs 46.21%)
        matched = any(
            abs(val - v) <= max(0.05, abs(v) * 0.02)
            for v in verified_nums
        )
        if not matched and tok not in unmatched_numbers:
            unmatched_numbers.append(tok)

    return {
        "citations_verified": len(unmatched_urls) == 0,
        "unmatched_urls": unmatched_urls,
        "numbers_verified": len(unmatched_numbers) == 0,
        "unmatched_numbers": unmatched_numbers[:10],
    }
