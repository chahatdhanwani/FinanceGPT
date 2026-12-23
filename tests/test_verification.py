"""Unit tests for the mandatory verification node (`agents/verification.py`)."""

from agents.verification import audit_final_response, run_verification_node
from config import settings


def _base_valid_state() -> dict:
    raw = {
        "ticker": "TEST",
        "valid": True,
        "currency": "USD",
        "profile": {"company_name": "Test Corp"},
        "statements_by_period": {
            "2025-12-31": {
                "revenue": 1000.0,
                "gross_profit": 500.0,
                "operating_income": 200.0,
                "net_income": 150.0,
                "interest_expense": 10.0,
                "total_assets": 2000.0,
                "current_assets": 400.0,
                "current_liabilities": 200.0,
                "total_debt": 300.0,
                "shareholder_equity": 1000.0,
                "operating_cash_flow": 250.0,
                "capital_expenditures": -50.0,
                "debt_repayment": None,
            }
        },
    }
    return {
        "analysis_intent": "ratio",
        "identified_companies": ["TEST"],
        "financial_data": {"TEST": raw},
        "calculated_metrics": {
            "companies": {
                "TEST": {
                    "valid": True,
                    "metrics_by_period": {
                        "2025-12-31": {
                            "gross_profit_margin": {"value": 0.50},
                            "current_ratio": {"value": 2.00},
                        }
                    },
                }
            },
            "compatibility_warnings": [],
        },
        "document_evidence": [],
        "news_evidence": [],
        "source_references": [{"id": "yfinance:TEST", "title": "Test Corp", "source_url": "https://example.com"}],
        "retry_count": 0,
        "errors": [],
    }


def test_verification_passes_on_consistent_state() -> None:
    res = run_verification_node(_base_valid_state())
    vs = res["verification_status"]
    assert vs["passed"] is True
    assert vs["needs_retry"] is False
    assert res["retry_count"] == 0


def test_verification_catches_tampered_calculation_and_triggers_retry() -> None:
    st = _base_valid_state()
    st["calculated_metrics"]["companies"]["TEST"]["metrics_by_period"]["2025-12-31"]["gross_profit_margin"]["value"] = 0.99
    res = run_verification_node(st)
    vs = res["verification_status"]
    assert vs["passed"] is False
    assert vs["needs_retry"] is True
    assert res["retry_count"] == 1
    assert any("Calculation mismatch" in f for f in vs["unresolved_flags"])


def test_verification_stops_retrying_at_max_retries() -> None:
    st = _base_valid_state()
    st["retry_count"] = settings.max_retries
    st["calculated_metrics"] = {"companies": {}}  # missing calc
    res = run_verification_node(st)
    vs = res["verification_status"]
    assert vs["passed"] is False
    assert vs["needs_retry"] is False
    assert res["retry_count"] == settings.max_retries


def test_verification_flags_low_confidence_or_untraceable_docs() -> None:
    st = _base_valid_state()
    st["document_evidence"] = [{"chunk_id": "missing_ref", "similarity_score": 0.12}]
    res = run_verification_node(st)
    vs = res["verification_status"]
    assert any("Low-confidence" in f for f in vs["unresolved_flags"])


def test_verification_preserves_compatibility_warnings() -> None:
    st = _base_valid_state()
    st["calculated_metrics"]["compatibility_warnings"] = ["Fiscal year-end dates differ across companies."]
    res = run_verification_node(st)
    vs = res["verification_status"]
    assert "Fiscal year-end dates differ across companies." in vs["unresolved_flags"]


def test_post_synthesis_audit_catches_ungrounded_numbers_and_urls() -> None:
    st = _base_valid_state()
    st["financial_data"]["TEST"]["statements_by_period"]["2025-12-31"]["capital_expenditures"] = -50_000_000.0
    good_text = (
        "Gross margin was 50.0%, current ratio was 2.00x, and CapEx was $50.0M on December 21, 2026 "
        "(`https://example.com`, [AAPL_10-K_2026-09-26.pdf])."
    )
    good_audit = audit_final_response(good_text, st)
    assert good_audit["citations_verified"] is True
    assert good_audit["numbers_verified"] is True

    bad_text = "Gross margin was 99.5% per https://hallucinated-source.example/fake."
    bad_audit = audit_final_response(bad_text, st)
    assert bad_audit["citations_verified"] is False
    assert bad_audit["numbers_verified"] is False
    assert "99.5" in bad_audit["unmatched_numbers"]


def test_negative_rag_does_not_force_financial_data_retry() -> None:
    st = {
        "analysis_intent": "doc_qa",
        "identified_companies": ["AAPL"],
        "financial_data": {},
        "calculated_metrics": {},
        "document_evidence": [],
        "news_evidence": [],
        "source_references": [],
        "tool_calls_log": [{"tool": "document_retrieval", "status": "ok"}],
        "retry_count": 0,
        "errors": [],
    }
    res = run_verification_node(st)
    vs = res["verification_status"]
    assert vs["status"] == "insufficient_evidence"
    assert vs["needs_retry"] is False
    assert res["retry_count"] == 0


def test_audit_ignores_24_7_brand_and_general_concept() -> None:
    gen_state = {"analysis_intent": "general_concept", "source_references": []}
    gen_audit = audit_final_response("Hypothetical EBITDA example: $500,000 revenue - $300,000 costs = $200,000.", gen_state)
    assert gen_audit["numbers_verified"] is True
    assert gen_audit["audit_status"] == "not_applicable"

    brand_state = {
        "analysis_intent": "news",
        "news_evidence": [{"title": "Apple Update", "snippet": "Sales grew."}],
        "source_references": [{"id": "n1", "source_url": "https://247wallst.com/a"}],
    }
    brand_audit = audit_final_response("Per 24/7 Wall St., Apple sales grew (https://247wallst.com/a).", brand_state)
    assert brand_audit["numbers_verified"] is True


def test_audit_preserves_legitimate_trailing_dot_in_urls() -> None:
    state = {
        "analysis_intent": "news",
        "news_evidence": [{"title": "Stripe, LLC - Wikipedia", "snippet": "Stripe is a payments company."}],
        "source_references": [{"id": "s1", "source_url": "https://en.wikipedia.org/wiki/Stripe,_Inc."}],
    }
    res = audit_final_response("See [Stripe, LLC](https://en.wikipedia.org/wiki/Stripe,_Inc.).", state)
    assert res["citations_verified"] is True
    assert res["unmatched_urls"] == []


def test_selected_sources_never_passes_without_retrieved_evidence() -> None:
    from agents.verification import run_verification_node

    state = {
        "analysis_intent": "selected_sources_qa",
        "scope_mode": "selected",
        "selected_sources": [{"id": "news:GEN:1", "title": "Groww", "doc_type": "news_article"}],
        "identified_companies": [],
        "financial_data": {},
        "calculated_metrics": {},
        "document_evidence": [],
        "news_evidence": [],
        "source_references": [],
        "tool_calls_log": [],
        "retry_count": 2,
    }
    out = run_verification_node(state)
    assert out["verification_status"]["passed"] is False
    assert out["verification_status"]["status"] == "failed"
