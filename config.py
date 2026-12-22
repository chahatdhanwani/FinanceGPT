"""Central configuration for FinSight.

Loads settings from environment variables (and `.env` if present), defines
repository paths, demonstration companies, configurable financial risk
thresholds, and reference Gemini pricing constants for cost tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CompanyInfo:
    """Metadata for a pre-configured demonstration company."""

    ticker: str
    name: str
    cik: str  # 10-digit zero-padded SEC EDGAR Central Index Key
    sector: str = "Technology"


DEMO_COMPANIES: Dict[str, CompanyInfo] = {
    # Technology
    "AAPL": CompanyInfo(ticker="AAPL", name="Apple Inc.", cik="0000320193", sector="Technology"),
    "MSFT": CompanyInfo(ticker="MSFT", name="Microsoft Corporation", cik="0000789019", sector="Technology"),
    "NVDA": CompanyInfo(ticker="NVDA", name="NVIDIA Corporation", cik="0001045810", sector="Technology"),
    "GOOGL": CompanyInfo(ticker="GOOGL", name="Alphabet Inc.", cik="0001652044", sector="Technology"),
    "META": CompanyInfo(ticker="META", name="Meta Platforms, Inc.", cik="0001326801", sector="Technology"),
    # Financial Services
    "JPM": CompanyInfo(ticker="JPM", name="JPMorgan Chase & Co.", cik="0000019617", sector="Financial Services"),
    "BAC": CompanyInfo(ticker="BAC", name="Bank of America Corporation", cik="0000070858", sector="Financial Services"),
    "GS": CompanyInfo(ticker="GS", name="The Goldman Sachs Group, Inc.", cik="0000886982", sector="Financial Services"),
    "V": CompanyInfo(ticker="V", name="Visa Inc.", cik="0001403161", sector="Financial Services"),
    # Healthcare
    "JNJ": CompanyInfo(ticker="JNJ", name="Johnson & Johnson", cik="0000200406", sector="Healthcare"),
    "UNH": CompanyInfo(ticker="UNH", name="UnitedHealth Group Incorporated", cik="0000731766", sector="Healthcare"),
    "PFE": CompanyInfo(ticker="PFE", name="Pfizer Inc.", cik="0000078003", sector="Healthcare"),
    # Energy
    "XOM": CompanyInfo(ticker="XOM", name="Exxon Mobil Corporation", cik="0000034088", sector="Energy"),
    "CVX": CompanyInfo(ticker="CVX", name="Chevron Corporation", cik="0000093410", sector="Energy"),
    "COP": CompanyInfo(ticker="COP", name="ConocoPhillips", cik="0001163165", sector="Energy"),
    # Automotive
    "TSLA": CompanyInfo(ticker="TSLA", name="Tesla, Inc.", cik="0001318605", sector="Automotive"),
    "F": CompanyInfo(ticker="F", name="Ford Motor Company", cik="0000037996", sector="Automotive"),
    # Retail & E-Commerce
    "AMZN": CompanyInfo(ticker="AMZN", name="Amazon.com, Inc.", cik="0001018724", sector="Retail"),
    "WMT": CompanyInfo(ticker="WMT", name="Walmart Inc.", cik="0000104169", sector="Retail"),
    "COST": CompanyInfo(ticker="COST", name="Costco Wholesale Corporation", cik="0000909832", sector="Retail"),
    # Consumer Goods
    "PG": CompanyInfo(ticker="PG", name="The Procter & Gamble Company", cik="0000080424", sector="Consumer Goods"),
    "KO": CompanyInfo(ticker="KO", name="The Coca-Cola Company", cik="0000021344", sector="Consumer Goods"),
    # Industrials
    "CAT": CompanyInfo(ticker="CAT", name="Caterpillar Inc.", cik="0000018230", sector="Industrials"),
    "BA": CompanyInfo(ticker="BA", name="The Boeing Company", cik="0000012927", sector="Industrials"),
    "GE": CompanyInfo(ticker="GE", name="GE Aerospace", cik="0000040545", sector="Industrials"),
}


# Transparent, configurable heuristic thresholds for financial risk indicators.
# These are analytical warning flags, NOT credit ratings or investment advice.
DEFAULT_RISK_THRESHOLDS: Dict[str, float] = {
    "debt_to_equity_increase_pct": 20.0,      # YoY or period-over-period % rise
    "total_debt_increase_pct": 25.0,          # Total debt % rise
    "revenue_decline_pct": 0.0,               # YoY revenue growth < 0%
    "margin_decline_bps": 200.0,              # Margin drop > 2.0 percentage points
    "current_ratio_watch": 1.2,               # Liquidity watch threshold
    "current_ratio_warning": 1.0,             # Liquidity warning threshold
    "interest_coverage_watch": 2.5,           # Interest coverage watch threshold
    "interest_coverage_warning": 1.5,         # Interest coverage warning threshold
}


# Reference paid-tier USD pricing per 1M tokens (for cost visibility when using
# paid keys). When using the Google AI Studio free tier, actual billed cost is $0.
MODEL_REFERENCE_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.15, "output": 0.60},
    "gemini-3.1-flash-lite": {"input": 0.15, "output": 0.60},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "default": {"input": 0.15, "output": 0.60},
}


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Local embeddings & RAG configuration
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    retrieval_confidence_threshold: float = Field(
        default=0.50, alias="RETRIEVAL_CONFIDENCE_THRESHOLD"
    )

    # Agent orchestration guardrails
    max_agent_iterations: int = Field(default=6, alias="MAX_AGENT_ITERATIONS")
    max_retries: int = Field(default=2, alias="MAX_RETRIES")
    tool_timeout_seconds: int = Field(default=25, alias="TOOL_TIMEOUT_SECONDS")
    request_timeout_seconds: int = Field(default=90, alias="REQUEST_TIMEOUT_SECONDS")

    # Data & caching configuration
    database_path: str = Field(default="data/finsight.db", alias="DATABASE_PATH")
    finance_cache_ttl_seconds: int = Field(default=43200, alias="FINANCE_CACHE_TTL_SECONDS")
    price_cache_ttl_seconds: int = Field(default=3600, alias="PRICE_CACHE_TTL_SECONDS")
    sec_user_agent: str = Field(
        default="FinSightResearchApp/1.0 (finsight-local-research@example.com)",
        alias="SEC_USER_AGENT",
    )

    # Network & logging
    backend_host: str = Field(default="127.0.0.1", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    backend_url: str = Field(default="http://127.0.0.1:8000", alias="BACKEND_URL")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Convenience resolved paths
    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def annual_reports_dir(self) -> Path:
        return self.data_dir / "annual_reports"

    @property
    def uploads_dir(self) -> Path:
        return self.annual_reports_dir / "uploads"

    @property
    def news_articles_dir(self) -> Path:
        return self.data_dir / "news_articles"

    @property
    def faiss_index_dir(self) -> Path:
        return self.data_dir / "faiss_index"

    @property
    def dataset_manifest_path(self) -> Path:
        return self.data_dir / "dataset_manifest.json"

    @property
    def db_path(self) -> Path:
        raw = Path(self.database_path)
        return raw if raw.is_absolute() else PROJECT_ROOT / raw

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


settings = Settings()


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for path in (
        settings.data_dir,
        settings.annual_reports_dir,
        settings.uploads_dir,
        settings.news_articles_dir,
        settings.faiss_index_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
