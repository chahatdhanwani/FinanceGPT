"""FastAPI backend endpoint and report export tests."""

from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "AAPL" in data["demo_companies"]


def test_manifest_and_sessions_endpoints() -> None:
    m_resp = client.get("/manifest")
    assert m_resp.status_code == 200
    assert "entries" in m_resp.json()

    s_create = client.post("/sessions?title=Test+Session")
    assert s_create.status_code == 200
    sid = s_create.json()["session_id"]

    s_msgs = client.get(f"/sessions/{sid}/messages")
    assert s_msgs.status_code == 200
    assert s_msgs.json()["session"]["session_id"] == sid


def test_invalid_pdf_upload_rejected() -> None:
    resp = client.post(
        "/ingest/pdf",
        files={"file": ("bad.txt", b"not a pdf", "text/plain")},
    )
    assert resp.status_code == 400


def test_news_ingest_blocks_ssrf() -> None:
    resp = client.post(
        "/ingest/news",
        json={"url": "http://127.0.0.1:8000/health", "ticker": "AAPL"},
    )
    assert resp.status_code == 400


def test_markdown_and_pdf_report_export() -> None:
    payload = {
        "title": "Apple & Microsoft Comparison",
        "structured_report": {
            "user_query": "Compare AAPL and MSFT",
            "identified_companies": ["AAPL", "MSFT"],
            "analysis_markdown": "## Executive Summary\n**Apple** and **Microsoft** remain highly profitable.",
            "calculated_metrics": {
                "comparison_table": [
                    {"metric": "gross_profit_margin", "AAPL": "46.20%", "MSFT": "69.80%"}
                ]
            },
            "verification_status": {"passed": True, "unresolved_flags": []},
            "source_references": [
                {"id": "yfinance:AAPL", "title": "Apple Financials", "type": "structured_financial_data", "period": "2026-09-30", "source_url": "https://finance.yahoo.com/quote/AAPL/financials"}
            ],
            "retry_count": 0,
        },
    }
    md_resp = client.post("/reports/export/markdown", json=payload)
    assert md_resp.status_code == 200
    assert b"Apple & Microsoft Comparison" in md_resp.content
    assert b"46.20%" in md_resp.content

    pdf_resp = client.post("/reports/export/pdf", json=payload)
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")


def test_sources_endpoint_splits_my_sources_and_preloaded() -> None:
    resp = client.get("/sources")
    assert resp.status_code == 200
    body = resp.json()
    assert "my_sources" in body
    assert "preloaded_kb" in body
    assert isinstance(body["preloaded_kb"], list)
    assert len(body["preloaded_kb"]) >= 10
