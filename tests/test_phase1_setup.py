"""Phase 1 smoke tests for config, SQLite storage, manifest helpers, and SSRF guard."""

from pathlib import Path

from backend.storage import SQLiteStore, load_manifest, save_manifest, upsert_manifest_entry
from config import DEMO_COMPANIES, DEFAULT_RISK_THRESHOLDS, settings
from scripts.collect_datasets import _is_safe_public_url


def test_demo_companies_configured() -> None:
    assert len(DEMO_COMPANIES) == 25
    for core in ("AAPL", "MSFT", "NVDA", "AMZN", "TSLA", "JPM", "XOM", "JNJ", "WMT", "CAT"):
        assert core in DEMO_COMPANIES
    for ticker, info in DEMO_COMPANIES.items():
        assert info.ticker == ticker
        assert len(info.cik) == 10 and info.cik.isdigit()


def test_default_settings_zero_cost_friendly() -> None:
    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.max_agent_iterations >= 1
    assert settings.max_retries >= 0
    assert 0.0 < settings.retrieval_confidence_threshold < 1.0
    assert "current_ratio_warning" in DEFAULT_RISK_THRESHOLDS


def test_sqlite_cache_sessions_and_trace(tmp_path: Path) -> None:
    db_file = tmp_path / "test_finsight.db"
    store = SQLiteStore(db_path=db_file)

    # Cache round-trip
    store.cache_set("k1", "yfinance", {"rev": 123}, ttl_seconds=60)
    assert store.cache_get("k1") == {"rev": 123}
    assert store.cache_get("missing") is None
    assert store.cache_stats()["yfinance"] == 1

    # Session & bounded messages round-trip
    sess = store.create_session("MSFT Analysis")
    sid = sess["session_id"]
    store.append_message(sid, "user", "Analyze Microsoft")
    store.append_message(sid, "assistant", "Here is MSFT's overview")
    store.update_session_context(sid, last_tickers=["MSFT"], summary="Discussed MSFT")

    fetched = store.get_session(sid)
    assert fetched is not None
    assert fetched["last_tickers"] == ["MSFT"]
    msgs = store.get_messages(sid, limit=10)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"

    # Execution trace round-trip
    trace_id = store.save_trace(
        session_id=sid,
        user_query="Analyze Microsoft",
        tools_invoked=[{"tool": "financial_data", "status": "ok", "duration_ms": 120}],
        verification_status={"passed": True},
        retry_count=0,
        duration_ms=450.0,
        input_tokens=100,
        output_tokens=50,
        estimated_cost_usd=0.0,
        model_name="gemini-3.5-flash-lite",
    )
    assert isinstance(trace_id, str) and len(trace_id) > 10


def test_manifest_atomic_upsert(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    upsert_manifest_entry(
        {"id": "entry:1", "ticker": "AAPL", "ingestion_status": "downloaded"},
        path=manifest_file,
    )
    upsert_manifest_entry(
        {"id": "entry:1", "ticker": "AAPL", "ingestion_status": "ingested"},
        path=manifest_file,
    )
    loaded = load_manifest(manifest_file)
    assert len(loaded["entries"]) == 1
    assert loaded["entries"][0]["ingestion_status"] == "ingested"
    save_manifest(loaded, manifest_file)
    assert manifest_file.exists()


def test_ssrf_guard_blocks_internal_and_non_http_urls() -> None:
    assert _is_safe_public_url("file:///etc/passwd") is False
    assert _is_safe_public_url("http://127.0.0.1:8000/health") is False
    assert _is_safe_public_url("http://localhost/admin") is False
    assert _is_safe_public_url("http://169.254.169.254/latest/meta-data/") is False
    assert _is_safe_public_url("http://10.0.0.1/secret") is False
    assert _is_safe_public_url("http://192.168.1.1/router") is False
