"""Unit tests for Tool 3: News Research Tool security, SSRF blocking, and fact/opinion tagging."""

import json
from pathlib import Path

from config import settings
from tools.news_research import (
    classify_fact_vs_opinion,
    ingest_news_url,
    is_safe_public_url,
    run_news_research_tool,
)


def test_ssrf_blocks_private_and_local_addresses() -> None:
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.10/",
        "http://172.16.0.1/",
    ):
        ok, _ = is_safe_public_url(bad_url)
        assert ok is False, f"Expected SSRF block for {bad_url}"


def test_ingest_news_url_rejects_ssrf_before_network() -> None:
    res = ingest_news_url("http://127.0.0.1:8000/health", ticker="AAPL")
    assert res["status"] == "blocked"


def test_fact_vs_opinion_classification() -> None:
    assert classify_fact_vs_opinion("Apple reported Q4 revenue of $94.9B and launched new MacBook models.") == "reported_fact"
    assert classify_fact_vs_opinion("1 Magnificent Seven Stock to Buy Confidently in 2027, analyst expects rally") == "commentary_or_opinion"


def test_local_news_corpus_search(monkeypatch) -> None:
    sample_articles = [
        {
            "id": "news:AMZN:sample1",
            "ticker": "AMZN",
            "company_name": "Amazon.com, Inc.",
            "title": "Amazon expands AI data center power agreements with nuclear deal",
            "source_name": "Example Finance",
            "source_url": "https://example.com/amzn-ai-nuclear",
            "published_at": "2026-01-15",
            "rss_summary": "Amazon announced new nuclear power agreements to support AI spending.",
            "article_text": "Amazon reported increased capital expenditure for AI infrastructure and signed a nuclear energy agreement.",
            "content_status": "full_text",
        }
    ]
    monkeypatch.setattr("tools.news_research._load_local_articles", lambda tickers=None: sample_articles)

    res = run_news_research_tool(
        query="AI spending nuclear deal",
        tickers=["AMZN"],
        max_results=3,
        discover_live=False,
    )
    assert res["status"] == "ok"
    assert len(res["articles"]) >= 1
    first = res["articles"][0]
    assert first["source_url"].startswith("http")
    assert first["title"]
    assert first["evidence_type"] in ("reported_fact", "commentary_or_opinion")


def test_unrelated_company_returns_no_articles() -> None:
    res = run_news_research_tool(
        query="Battery Smart India battery swapping network",
        tickers=None,
        max_results=5,
        discover_live=False,
    )
    assert res["status"] == "no_articles"
    assert res["articles"] == []
