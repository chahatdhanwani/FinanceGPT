"""Offline integration tests for LangGraph orchestration (`agents/workflow.py`)."""

from typing import Any, List
from unittest.mock import patch

from langchain_core.messages import AIMessage

from agents.orchestrator import extract_tickers_and_intent
from agents.workflow import _balance_document_evidence, run_finsight_query


class ScriptedFakeLLM:
    """Deterministic scripted LLM supporting `.bind_tools()` and `.invoke()`."""

    def __init__(self, responses: List[AIMessage]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def bind_tools(self, tools: Any) -> "ScriptedFakeLLM":
        return self

    def invoke(self, messages: Any) -> AIMessage:
        if self._idx < len(self._responses):
            msg = self._responses[self._idx]
            self._idx += 1
            return msg
        return AIMessage(content="Grounded response complete.")


def _mock_financial_data_tool(tickers, periods=3, include_price_history=True):
    companies = {}
    for tk in tickers:
        companies[tk.upper()] = {
            "ticker": tk.upper(),
            "valid": True,
            "currency": "USD",
            "profile": {"company_name": f"{tk.upper()} Corp", "market_cap": 1_000_000_000},
            "reporting_periods": ["2025-12-31", "2024-12-31"],
            "statements_by_period": {
                "2025-12-31": {
                    "revenue": 1200.0,
                    "gross_profit": 600.0,
                    "operating_income": 300.0,
                    "net_income": 240.0,
                    "interest_expense": 20.0,
                    "total_assets": 2000.0,
                    "current_assets": 500.0,
                    "current_liabilities": 250.0,
                    "total_debt": 400.0,
                    "cash_and_equivalents": 200.0,
                    "shareholder_equity": 1000.0,
                    "operating_cash_flow": 320.0,
                    "capital_expenditures": -70.0,
                    "debt_repayment": None,
                },
                "2024-12-31": {
                    "revenue": 1000.0,
                    "gross_profit": 450.0,
                    "operating_income": 200.0,
                    "net_income": 150.0,
                    "interest_expense": 20.0,
                    "total_assets": 1800.0,
                    "current_assets": 450.0,
                    "current_liabilities": 250.0,
                    "total_debt": 350.0,
                    "cash_and_equivalents": 180.0,
                    "shareholder_equity": 900.0,
                    "operating_cash_flow": 250.0,
                    "capital_expenditures": -50.0,
                    "debt_repayment": None,
                },
            },
            "missing_fields": {"2025-12-31": ["debt_repayment"]},
            "source_url": f"https://finance.yahoo.com/quote/{tk.upper()}/financials",
        }
    return {
        "status": "ok",
        "valid_tickers": [t.upper() for t in tickers],
        "invalid_tickers": [],
        "companies": companies,
    }


def test_selective_tool_calling_and_verification_pass() -> None:
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "financial_data", "args": {"tickers": ["AAPL"]}, "id": "c1"}],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "financial_calculator", "args": {"tickers": ["AAPL"]}, "id": "c2"}],
                usage_metadata={"input_tokens": 120, "output_tokens": 20, "total_tokens": 140},
            ),
            AIMessage(content="Done gathering metrics.", usage_metadata={"input_tokens": 80, "output_tokens": 10, "total_tokens": 90}),
            AIMessage(content="## Executive Summary\nApple's current ratio is 2.00x.", usage_metadata={"input_tokens": 200, "output_tokens": 40, "total_tokens": 240}),
        ]
    )

    with patch("agents.orchestrator.run_financial_data_tool", side_effect=_mock_financial_data_tool):
        result = run_finsight_query(
            user_query="What is Apple's current ratio and gross margin?",
            llm_factory=lambda: fake_llm,
        )

    invoked = [t["tool"] for t in result["tool_calls_log"]]
    assert invoked == ["financial_data", "financial_calculator"]
    assert result["verification_status"]["passed"] is True
    assert result["retry_count"] == 0
    assert result["token_usage"]["input_tokens"] == 500
    assert "Executive Summary" in result["final_response"]


def test_verification_retry_loop_recovers_missing_calculator() -> None:
    # LLM initially forgets to call financial_calculator -> verification triggers retry -> LLM calls it
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "financial_data", "args": {"tickers": ["MSFT"]}, "id": "c1"}],
            ),
            AIMessage(content="I fetched Microsoft data."),
            # Triggered after verification retry guidance:
            AIMessage(
                content="",
                tool_calls=[{"name": "financial_calculator", "args": {"tickers": ["MSFT"]}, "id": "c2"}],
            ),
            AIMessage(content="Calculations done."),
            AIMessage(content="## Executive Summary\nMicrosoft metrics verified."),
        ]
    )

    with patch("agents.orchestrator.run_financial_data_tool", side_effect=_mock_financial_data_tool):
        result = run_finsight_query(
            user_query="Calculate Microsoft's debt-to-equity ratio.",
            llm_factory=lambda: fake_llm,
        )

    assert result["retry_count"] == 1
    assert result["verification_status"]["passed"] is True
    assert [t["tool"] for t in result["tool_calls_log"]] == ["financial_data", "financial_calculator"]


def test_out_of_scope_query_skips_tools() -> None:
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="Out of scope."),
            AIMessage(content="FinSight is focused on financial research and cannot answer cooking recipes."),
        ]
    )
    result = run_finsight_query(
        user_query="Give me a pasta recipe",
        llm_factory=lambda: fake_llm,
    )
    assert result["analysis_intent"] == "out_of_scope"
    assert result["tool_calls_log"] == []


def test_conversational_followup_ticker_carryover() -> None:
    tickers, intent, _ = extract_tickers_and_intent(
        "How has its debt changed over the past three years?",
        prior_tickers=["MSFT"],
    )
    assert tickers == ["MSFT"]
    assert intent == "risk"

    tickers2, intent2, _ = extract_tickers_and_intent(
        "Compare that with Apple",
        prior_tickers=["MSFT"],
    )
    assert set(tickers2) == {"AAPL", "MSFT"}
    assert intent2 == "comparison"

    # Unrelated conceptual question MUST NOT inherit prior MSFT ticker
    tickers3, intent3, _ = extract_tickers_and_intent(
        "What is compound interest?",
        prior_tickers=["MSFT"],
    )
    assert tickers3 == []
    assert intent3 == "general_concept"


def test_general_concept_uses_fast_direct_path_without_tools() -> None:
    fake_llm = ScriptedFakeLLM([AIMessage(content="Compound interest earns interest on both principal and prior interest.")])
    result = run_finsight_query(
        user_query="What is compound interest?",
        prior_tickers=["MSFT"],
        llm_factory=lambda: fake_llm,
    )
    assert result["analysis_intent"] == "general_concept"
    assert result["identified_companies"] == []
    assert result["tool_calls_log"] == []
    assert result["verification_status"]["status"] == "not_applicable"
    assert "Compound interest" in result["final_response"]


def test_balance_document_evidence_across_companies() -> None:
    docs = [
        {"ticker": "AAPL", "chunk_id": f"a{i}"} for i in range(6)
    ] + [
        {"ticker": "MSFT", "chunk_id": f"m{i}"} for i in range(6)
    ]
    balanced = _balance_document_evidence(docs, limit=6)
    assert len([d for d in balanced if d["ticker"] == "AAPL"]) == 3
    assert len([d for d in balanced if d["ticker"] == "MSFT"]) == 3


def test_bounded_post_synthesis_correction_pass() -> None:
    # Synthesis first outputs hallucinated 99.5%, then bounded correction fixes it to 50.0%
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="", tool_calls=[{"name": "financial_data", "args": {"tickers": ["AAPL"]}, "id": "c1"}]),
            AIMessage(content="", tool_calls=[{"name": "financial_calculator", "args": {"tickers": ["AAPL"]}, "id": "c2"}]),
            AIMessage(content="Tools done."),
            AIMessage(content="## Executive Summary\nGross margin was 99.5%."),
            AIMessage(content="## Executive Summary\nGross margin was 50.0%."),
        ]
    )
    with patch("agents.orchestrator.run_financial_data_tool", side_effect=_mock_financial_data_tool):
        result = run_finsight_query(
            user_query="What is Apple's gross margin?",
            llm_factory=lambda: fake_llm,
        )
    audit = result["verification_status"]["post_synthesis_audit"]
    assert audit["correction_attempted"] is True
    assert audit["correction_resolved"] is True
    assert audit["numbers_verified"] is True
    assert "50.0%" in result["final_response"]


def test_sanitize_markdown_output_fixes_katex_and_citations() -> None:
    from agents.workflow import _sanitize_markdown_output
    from frontend.components.chat import _escape_streamlit_dollars

    raw = (
        "Check `[AAPL_10-K_2026-09-26.pdf (PDF Page 9)](https://sec.gov/a.htm)` "
        "and [.ABNB_10K_2025-12-31.pdf, page 8](http://localhost:8501/local_upload://ABNB_10K_2025-12-31.pdf) "
        "and Total Debt: \\14,719,000,000$ / $82,137,000,000."
    )
    cleaned = _sanitize_markdown_output(raw)
    assert "`[" not in cleaned
    assert "local_upload://" not in cleaned
    assert "[.ABNB" not in cleaned
    assert "\\14,719" not in cleaned
    escaped = _escape_streamlit_dollars(cleaned)
    assert "\\$14,719,000,000" in escaped
    assert "\\$82,137,000,000" in escaped


def test_selected_source_mode_blocks_external_financial_data() -> None:
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="", tool_calls=[{"name": "financial_data", "args": {"tickers": ["AAPL"]}, "id": "c1"}]),
            AIMessage(content="Only selected sources allowed."),
            AIMessage(content="Retry 1: no external financial data."),
            AIMessage(content="Retry 2: no external financial data."),
            AIMessage(content="Selected sources only mode is active; external financial data was not fetched."),
        ]
    )
    result = run_finsight_query(
        user_query="Summarise the selected article",
        scope_mode="selected",
        selected_sources=[{"id": "news:GEN:abc123", "title": "Test Article", "doc_type": "news_article"}],
        llm_factory=lambda: fake_llm,
    )
    assert result["financial_data"] == {}
    assert "Selected sources only mode is active" in result["final_response"]


def test_selected_sources_generic_compare_both_and_intent() -> None:
    tickers, intent, _ = extract_tickers_and_intent(
        "explain the second article",
        scope_mode="selected",
        selected_sources=[
            {"id": "news:GEN:1", "title": "Groww", "doc_type": "news_article"},
            {"id": "news:GEN:2", "title": "Rafale", "doc_type": "news_article"},
        ],
    )
    assert tickers == []
    assert intent == "selected_sources_qa"

    # Simulate LLM initially skipping news_research on "compare both and summarise",
    # then verification forcing a retry that invokes news_research.
    fake_llm = ScriptedFakeLLM(
        [
            AIMessage(content="Please provide company tickers."),
            AIMessage(content="", tool_calls=[{"name": "news_research", "args": {"query": "compare both and summarise"}, "id": "c1"}]),
            AIMessage(content="Retrieved both articles."),
            AIMessage(content="Article 1 covers Groww reaching 5 crore demat accounts; Article 2 covers the Rafale deal."),
        ]
    )
    fake_articles = {
        "status": "ok",
        "articles": [
            {
                "source_index": 1,
                "id": "news:GEN:36f202a6ef",
                "title": "Groww crosses 5 crore demat accounts",
                "source_name": "thehindubusinessline.com",
                "source_url": "https://example.com/groww",
                "published_at": "retrieved_2026-12-23",
                "content_status": "full_text",
                "evidence_type": "reported_fact",
                "snippet": "Groww crossed 5 crore demat accounts.",
            },
            {
                "source_index": 2,
                "id": "news:GEN:0ee917dbcd",
                "title": "India's Rs 3.25 lakh crore Rafale deal with France",
                "source_name": "example.com",
                "source_url": "https://example.com/rafale",
                "published_at": "retrieved_2026-12-23",
                "content_status": "full_text",
                "evidence_type": "reported_fact",
                "snippet": "India and France are nearing a Rs 3.25 lakh crore Rafale deal.",
            },
        ],
    }
    with patch("agents.orchestrator.run_news_research_tool", return_value=fake_articles):
        result = run_finsight_query(
            user_query="compare both and summarise",
            scope_mode="selected",
            selected_sources=[
                {"id": "news:GEN:36f202a6ef", "title": "Groww", "doc_type": "news_article"},
                {"id": "news:GEN:0ee917dbcd", "title": "Rafale", "doc_type": "news_article"},
            ],
            llm_factory=lambda: fake_llm,
        )
    assert result["retry_count"] == 1
    assert result["verification_status"]["passed"] is True
    assert len(result["news_evidence"]) == 2
    assert len(result["source_references"]) == 2
