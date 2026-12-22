"""Collect real initial datasets for FinSight and maintain `dataset_manifest.json`.

Data collected (ZERO fabrication, ZERO paywall bypassing):
1. Structured financial metadata via `yfinance` for the 5 demonstration companies
   (last 3 available annual reporting periods), cached in SQLite.
2. Two most recent Form 10-K filings per company from official SEC EDGAR
   (`data.sec.gov` + `sec.gov/Archives/edgar/data/...`), converted cleanly from
   the official HTML filing into a paginated searchable PDF for Phase 3 RAG.
3. Approximately 5 publicly accessible financial news articles per company via
   `yfinance` news metadata and public RSS feeds (plus SSRF-safe text extraction
   where publicly permitted).

Usage:
    python scripts/collect_datasets.py
    python scripts/collect_datasets.py --only yfinance
    python scripts/collect_datasets.py --only filings
    python scripts/collect_datasets.py --only news
"""

from __future__ import annotations

import argparse
import hashlib
import html
import ipaddress
import json
import logging
import re
import socket
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import feedparser
import pymupdf
import httpx
import trafilatura
import yfinance as yf
from bs4 import BeautifulSoup

from backend.storage import SQLiteStore, load_manifest, save_manifest
from config import DEMO_COMPANIES, CompanyInfo, ensure_directories, settings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger("finsight.collect_datasets")

# Polite delay between external requests
SEC_REQUEST_DELAY_SEC = 0.35
HTTP_TIMEOUT_SEC = 30.0
MAX_DOWNLOAD_BYTES = 30 * 1024 * 1024  # 30 MB safety limit
MAX_10K_PDF_CHARS = 650_000  # Store full 10-K disclosures cleanly with zero truncation for these filings


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_safe_public_url(url: str) -> bool:
    """Reject non-http(s) URLs and URLs resolving to private/internal networks."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    hostname = parsed.hostname.lower()
    if hostname in ("localhost", "localhost.localdomain"):
        return False
    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False
    for info in addr_infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False
    return True


def _upsert_entry(entries_by_id: Dict[str, Dict[str, Any]], entry: Dict[str, Any]) -> None:
    entry["updated_at"] = _utc_now_iso()
    entries_by_id[entry["id"]] = entry


def _normalize_pdf_text(text: str) -> str:
    """Normalize common Unicode punctuation so built-in PDF Helvetica renders cleanly."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00a0": " ",
        "\u200b": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Keep printable Latin-1 / ASCII characters to prevent '?' glyph artifacts
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def _clean_html_to_text(raw_html: str) -> str:
    """Convert SEC EDGAR iXBRL/HTML filing into clean, readable plain text."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        tag.decompose()
    # Also remove elements explicitly marked display:none (hidden XBRL tags)
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.IGNORECASE)):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = html.unescape(text)
    lines: List[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t\xa0]+", " ", raw_line).strip()
        if line:
            lines.append(line)
    # Merge consecutive very short table fragments/punctuation slightly less aggressively:
    # keep line breaks for readability, collapse 3+ blank lines.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return _normalize_pdf_text(cleaned)


def _write_text_to_pdf(
    output_path: Path,
    title: str,
    subtitle: str,
    source_url: str,
    body_text: str,
    max_chars: int = MAX_10K_PDF_CHARS,
) -> Tuple[int, bool]:
    """Render cleaned filing text into a searchable, paginated PDF using PyMuPDF.

    Uses deterministic word-wrapping and fixed lines-per-page so ZERO text is
    silently dropped by textbox overflow. Returns (page_count, was_truncated).
    """
    was_truncated = len(body_text) > max_chars
    text_to_render = body_text[:max_chars]
    if was_truncated:
        text_to_render += (
            f"\n\n[NOTE: Filing text truncated at {max_chars:,} characters. "
            f"Full official filing is available at: {source_url}]"
        )

    safe_title = _normalize_pdf_text(title)
    safe_subtitle = _normalize_pdf_text(subtitle)
    header_prefix = [
        safe_title,
        safe_subtitle,
        f"Official Source: {source_url}",
        "=" * 92,
        "",
    ]

    wrap_width = 108
    lines_per_page = 66
    wrapped_lines: List[str] = list(header_prefix)
    for raw_line in text_to_render.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            wrapped_lines.append("")
            continue
        # Join adjacent tiny lines? Keep exact wrapped lines so tables remain readable.
        wrapped_lines.extend(
            textwrap.wrap(
                stripped,
                width=wrap_width,
                break_long_words=True,
                break_on_hyphens=False,
            )
            or [""]
        )

    doc = pymupdf.open()
    page_w, page_h = pymupdf.paper_size("letter")
    margin_x = 42
    header_y = 28
    start_y = 52
    line_height = 10.6
    total_lines = len(wrapped_lines)

    for page_idx, start_i in enumerate(range(0, total_lines, lines_per_page), start=1):
        page = doc.new_page(width=page_w, height=page_h)
        header_line = f"{safe_title}  |  {safe_subtitle}  |  Page {page_idx}"
        page.insert_text(
            (margin_x, header_y),
            header_line[:135],
            fontsize=7.5,
            fontname="helv",
            color=(0.35, 0.38, 0.45),
        )
        page.draw_line((margin_x, header_y + 5), (page_w - margin_x, header_y + 5), color=(0.82, 0.84, 0.88), width=0.5)
        chunk = wrapped_lines[start_i : start_i + lines_per_page]
        block = "\n".join(chunk)
        # insert_text with line_height handles exact multi-line blocks without overflow drops
        page.insert_text(
            (margin_x, start_y),
            block,
            fontsize=8.0,
            fontname="helv",
            color=(0.10, 0.10, 0.12),
            lineheight=line_height / 8.0,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path), deflate=True)
    pages = len(doc)
    doc.close()
    return pages, was_truncated


# ----------------------------------------------------------------------
# 1. Structured Financial Data Metadata (yfinance)
# ----------------------------------------------------------------------
def collect_yfinance_snapshots(
    store: SQLiteStore,
    entries_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"ok": 0, "failed": 0, "companies": {}}
    for ticker, company in DEMO_COMPANIES.items():
        logger.info("Fetching yfinance metadata for %s (%s)...", ticker, company.name)
        entry_id = f"yfinance:{ticker}"
        try:
            tk = yf.Ticker(ticker)
            info = tk.info or {}
            inc = tk.income_stmt
            bal = tk.balance_sheet
            cf = tk.cashflow
            periods: List[str] = []
            if inc is not None and not inc.empty:
                periods = sorted([str(col.date()) if hasattr(col, "date") else str(col) for col in inc.columns], reverse=True)[:3]

            snapshot = {
                "ticker": ticker,
                "company_name": info.get("longName") or info.get("shortName") or company.name,
                "currency": info.get("currency", "USD"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "annual_periods": periods,
                "has_income_stmt": inc is not None and not inc.empty,
                "has_balance_sheet": bal is not None and not bal.empty,
                "has_cash_flow": cf is not None and not cf.empty,
                "retrieved_at": _utc_now_iso(),
                "source": "yfinance",
                "data_origin": "live",
            }
            store.cache_set(
                cache_key=f"phase1_snapshot:{ticker}",
                namespace="yfinance_snapshot",
                payload=snapshot,
                ttl_seconds=settings.finance_cache_ttl_seconds,
            )
            _upsert_entry(
                entries_by_id,
                {
                    "id": entry_id,
                    "company_name": snapshot["company_name"],
                    "ticker": ticker,
                    "title": f"{company.name} — Structured Financial Statements (3 Annual Periods)",
                    "source_url": f"https://finance.yahoo.com/quote/{ticker}/financials",
                    "reporting_period_or_date": ", ".join(periods) if periods else "unavailable",
                    "doc_type": "structured_yfinance",
                    "local_path": f"{settings.database_path}#api_cache:phase1_snapshot:{ticker}",
                    "ingestion_status": "cached" if periods else "partial",
                    "data_origin": "live",
                    "currency": snapshot["currency"],
                    "notes": f"Periods found: {len(periods)}",
                },
            )
            summary["ok"] += 1
            summary["companies"][ticker] = {
                "status": "ok" if periods else "partial",
                "periods": periods,
                "currency": snapshot["currency"],
            }
        except Exception as exc:
            logger.warning("Failed yfinance fetch for %s: %s", ticker, exc)
            _upsert_entry(
                entries_by_id,
                {
                    "id": entry_id,
                    "company_name": company.name,
                    "ticker": ticker,
                    "title": f"{company.name} — Structured Financial Statements",
                    "source_url": f"https://finance.yahoo.com/quote/{ticker}/financials",
                    "reporting_period_or_date": "unavailable",
                    "doc_type": "structured_yfinance",
                    "local_path": None,
                    "ingestion_status": "failed",
                    "data_origin": "live",
                    "notes": str(exc)[:240],
                },
            )
            summary["failed"] += 1
            summary["companies"][ticker] = {"status": "failed", "error": str(exc)}
    return summary


# ----------------------------------------------------------------------
# 2. SEC EDGAR Form 10-K Filings (Target: 2 per company = 10 total)
# ----------------------------------------------------------------------
def _find_recent_10k_filings(submissions_json: Dict[str, Any], limit: int = 2) -> List[Dict[str, str]]:
    recent = submissions_json.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    accession_numbers = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    found: List[Dict[str, str]] = []
    for i, form_type in enumerate(forms):
        if form_type != "10-K":
            continue
        found.append(
            {
                "form": form_type,
                "filing_date": filing_dates[i] if i < len(filing_dates) else "",
                "report_date": report_dates[i] if i < len(report_dates) else "",
                "accession_number": accession_numbers[i] if i < len(accession_numbers) else "",
                "primary_document": primary_docs[i] if i < len(primary_docs) else "",
            }
        )
        if len(found) >= limit:
            break
    return found


def collect_sec_10k_filings(
    entries_by_id: Dict[str, Dict[str, Any]],
    filings_per_company: int = 2,
) -> Dict[str, Any]:
    headers = {
        "User-Agent": settings.sec_user_agent,
        "Accept-Encoding": "gzip, deflate",
    }
    summary: Dict[str, Any] = {"downloaded": 0, "skipped_existing": 0, "failed": 0, "files": []}

    with httpx.Client(headers=headers, timeout=HTTP_TIMEOUT_SEC, follow_redirects=True) as client:
        for ticker, company in DEMO_COMPANIES.items():
            cik_padded = company.cik.zfill(10)
            cik_int = str(int(cik_padded))
            sub_url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
            logger.info("Querying SEC EDGAR submissions for %s (CIK %s)...", ticker, cik_padded)
            try:
                time.sleep(SEC_REQUEST_DELAY_SEC)
                resp = client.get(sub_url)
                resp.raise_for_status()
                filings = _find_recent_10k_filings(resp.json(), limit=filings_per_company)
            except Exception as exc:
                logger.warning("Failed SEC submissions lookup for %s: %s", ticker, exc)
                summary["failed"] += filings_per_company
                _upsert_entry(
                    entries_by_id,
                    {
                        "id": f"sec10k:{ticker}:lookup",
                        "company_name": company.name,
                        "ticker": ticker,
                        "title": f"{company.name} — SEC EDGAR 10-K Lookup",
                        "source_url": sub_url,
                        "reporting_period_or_date": "unavailable",
                        "doc_type": "10-K",
                        "local_path": None,
                        "ingestion_status": "failed",
                        "data_origin": "live",
                        "notes": str(exc)[:240],
                    },
                )
                continue

            for fmeta in filings:
                acc_nodash = fmeta["accession_number"].replace("-", "")
                primary_doc = fmeta["primary_document"]
                report_date = fmeta["report_date"] or fmeta["filing_date"]
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{primary_doc}"
                filename = f"{ticker}_10-K_{report_date}.pdf"
                pdf_path = settings.annual_reports_dir / filename
                rel_path = str(pdf_path.relative_to(PROJECT_ROOT))
                entry_id = f"sec10k:{ticker}:{report_date}"

                if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
                    logger.info("Skipping existing %s", filename)
                    summary["skipped_existing"] += 1
                    summary["files"].append(rel_path)
                    if entry_id not in entries_by_id:
                        _upsert_entry(
                            entries_by_id,
                            {
                                "id": entry_id,
                                "company_name": company.name,
                                "ticker": ticker,
                                "title": f"{company.name} Form 10-K (FY ending {report_date})",
                                "source_url": doc_url,
                                "reporting_period_or_date": report_date,
                                "filing_date": fmeta["filing_date"],
                                "doc_type": "10-K",
                                "local_path": rel_path,
                                "sha256": _sha256_file(pdf_path),
                                "ingestion_status": "downloaded",
                                "data_origin": "live",
                                "notes": "Existing PDF retained (converted from official SEC EDGAR 10-K HTML).",
                            },
                        )
                    continue

                try:
                    time.sleep(SEC_REQUEST_DELAY_SEC)
                    logger.info("Downloading %s 10-K (%s) from SEC EDGAR...", ticker, report_date)
                    doc_resp = client.get(doc_url)
                    doc_resp.raise_for_status()
                    if len(doc_resp.content) > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"Filing exceeded {MAX_DOWNLOAD_BYTES} byte safety cap")
                    cleaned_text = _clean_html_to_text(doc_resp.text)
                    if len(cleaned_text) < 2000:
                        raise ValueError("Extracted filing text unexpectedly short")
                    page_count, truncated = _write_text_to_pdf(
                        output_path=pdf_path,
                        title=f"{company.name} ({ticker}) — Form 10-K",
                        subtitle=f"Fiscal Period End: {report_date} | Filed: {fmeta['filing_date']}",
                        source_url=doc_url,
                        body_text=cleaned_text,
                    )
                    sha = _sha256_file(pdf_path)
                    size_kb = round(pdf_path.stat().st_size / 1024, 1)
                    note = (
                        f"Converted from official SEC EDGAR Form 10-K HTML ({page_count} PDF pages, {size_kb} KB)."
                    )
                    if truncated:
                        note += f" Text capped at {MAX_10K_PDF_CHARS:,} chars for compact local RAG; see source_url for complete filing."
                    _upsert_entry(
                        entries_by_id,
                        {
                            "id": entry_id,
                            "company_name": company.name,
                            "ticker": ticker,
                            "title": f"{company.name} Form 10-K (FY ending {report_date})",
                            "source_url": doc_url,
                            "reporting_period_or_date": report_date,
                            "filing_date": fmeta["filing_date"],
                            "doc_type": "10-K",
                            "local_path": rel_path,
                            "sha256": sha,
                            "pdf_pages": page_count,
                            "raw_html_chars": len(cleaned_text),
                            "truncated": truncated,
                            "ingestion_status": "downloaded",
                            "data_origin": "live",
                            "notes": note,
                        },
                    )
                    summary["downloaded"] += 1
                    summary["files"].append(rel_path)
                except Exception as exc:
                    logger.warning("Failed to fetch/convert %s 10-K (%s): %s", ticker, report_date, exc)
                    summary["failed"] += 1
                    _upsert_entry(
                        entries_by_id,
                        {
                            "id": entry_id,
                            "company_name": company.name,
                            "ticker": ticker,
                            "title": f"{company.name} Form 10-K (FY ending {report_date})",
                            "source_url": doc_url,
                            "reporting_period_or_date": report_date,
                            "filing_date": fmeta["filing_date"],
                            "doc_type": "10-K",
                            "local_path": None,
                            "ingestion_status": "failed",
                            "data_origin": "live",
                            "notes": str(exc)[:240],
                        },
                    )
    return summary


# ----------------------------------------------------------------------
# 3. Public Financial News Articles (Target: ~5 per company = ~25 total)
# ----------------------------------------------------------------------
def _extract_yfinance_news_items(ticker: str) -> List[Dict[str, str]]:
    """Normalize both legacy and newer yfinance `.news` payloads."""
    items: List[Dict[str, str]] = []
    try:
        raw_news = yf.Ticker(ticker).news or []
    except Exception as exc:
        logger.warning("yfinance news failed for %s: %s", ticker, exc)
        return items

    for raw in raw_news:
        content = raw.get("content") if isinstance(raw.get("content"), dict) else raw
        title = content.get("title") or raw.get("title") or ""
        canonical = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        url = canonical.get("url") if isinstance(canonical, dict) else content.get("link") or raw.get("link") or ""
        provider = content.get("provider") or {}
        source_name = (
            provider.get("displayName")
            if isinstance(provider, dict)
            else content.get("publisher") or raw.get("publisher") or "Yahoo Finance"
        )
        pub_date = content.get("pubDate") or content.get("displayTime") or ""
        if not pub_date and raw.get("providerPublishTime"):
            pub_date = datetime.fromtimestamp(raw["providerPublishTime"], tz=timezone.utc).isoformat()
        summary_text = content.get("summary") or content.get("description") or ""
        if title and url:
            items.append(
                {
                    "title": title.strip(),
                    "url": url.strip(),
                    "source_name": str(source_name).strip(),
                    "published_at": str(pub_date).strip(),
                    "rss_summary": BeautifulSoup(summary_text, "html.parser").get_text(" ", strip=True),
                    "discovery_channel": "yfinance_news",
                }
            )
    return items


def _extract_google_news_rss(company: CompanyInfo, max_items: int = 25) -> List[Dict[str, str]]:
    """Public RSS discovery via Google News RSS feed across focused financial queries."""
    queries = [
        f"{company.name} {company.ticker} stock earnings",
        f"{company.name} {company.ticker} revenue financial",
        f"{company.ticker} company news {company.sector}",
    ]
    items: List[Dict[str, str]] = []
    seen = set()
    for query in queries:
        if len(items) >= max_items:
            break
        rss_url = f"https://news.google.com/rss/search?q={httpx.QueryParams({'q': query})['q']}&hl=en-US&gl=US&ceid=US:en"
        try:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries:
                title = getattr(entry, "title", "").strip()
                link = getattr(entry, "link", "").strip()
                if not title or not link or link in seen:
                    continue
                seen.add(link)
                pub = getattr(entry, "published", "").strip()
                source = ""
                if hasattr(entry, "source") and isinstance(entry.source, dict):
                    source = entry.source.get("title", "")
                summary = BeautifulSoup(getattr(entry, "summary", ""), "html.parser").get_text(" ", strip=True)
                items.append(
                    {
                        "title": title,
                        "url": link,
                        "source_name": source or "Google News RSS",
                        "published_at": pub,
                        "rss_summary": summary,
                        "discovery_channel": "google_news_rss",
                    }
                )
                if len(items) >= max_items:
                    break
        except Exception as exc:
            logger.warning("RSS fallback failed for %s (%s): %s", company.ticker, query, exc)
    return items


def _fetch_public_article_text(client: httpx.Client, url: str) -> Tuple[str, str]:
    """Fetch public article text without bypassing paywalls or internal networks.

    Returns (extracted_text, status) where status is one of:
    `full_text`, `paywalled_metadata_only`, `metadata_only`, `blocked_unsafe_url`.
    """
    if not _is_safe_public_url(url):
        return "", "blocked_unsafe_url"
    try:
        resp = client.get(url)
        if resp.status_code in (401, 402, 403, 451):
            return "", "paywalled_metadata_only"
        if resp.status_code >= 400:
            return "", "metadata_only"
        ctype = resp.headers.get("content-type", "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            return "", "metadata_only"
        if len(resp.content) > 5 * 1024 * 1024:
            return "", "metadata_only"
        extracted = trafilatura.extract(resp.text, include_comments=False, include_tables=False) or ""
        extracted = extracted.strip()
        if len(extracted) >= 350:
            return extracted[:15000], "full_text"
        return "", "metadata_only"
    except Exception:
        return "", "metadata_only"


def collect_news_articles(
    entries_by_id: Dict[str, Dict[str, Any]],
    articles_per_company: int = 20,
) -> Dict[str, Any]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) FinSight/1.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    summary: Dict[str, Any] = {"total": 0, "unique_urls": 0, "full_text": 0, "metadata_only": 0, "per_company": {}}

    # Global deduplication across all 25 companies (also preserves existing unique articles)
    global_seen_urls: set[str] = set()
    global_seen_titles: set[str] = set()

    with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True) as client:
        for ticker, company in DEMO_COMPANIES.items():
            out_path = settings.news_articles_dir / f"{ticker}.json"
            existing_articles: List[Dict[str, Any]] = []
            if out_path.exists():
                try:
                    existing_articles = json.loads(out_path.read_text(encoding="utf-8"))
                except Exception:
                    existing_articles = []

            collected: List[Dict[str, Any]] = []
            for art in existing_articles:
                norm_u = (art.get("source_url") or "").split("?")[0].rstrip("/")
                norm_t = (art.get("title") or "").lower().strip()
                if norm_u and norm_u not in global_seen_urls and norm_t not in global_seen_titles:
                    global_seen_urls.add(norm_u)
                    global_seen_titles.add(norm_t)
                    collected.append(art)
                    if len(collected) >= articles_per_company:
                        break

            if len(collected) < articles_per_company:
                logger.info("Collecting public financial news for %s (have %d, target %d)...", ticker, len(collected), articles_per_company)
                candidates = _extract_yfinance_news_items(ticker)
                candidates.extend(_extract_google_news_rss(company, max_items=30))

                to_fetch: List[Dict[str, str]] = []
                for cand in candidates:
                    if len(collected) + len(to_fetch) >= articles_per_company:
                        break
                    norm_url = cand["url"].split("?")[0].rstrip("/")
                    norm_title = cand["title"].lower().strip()
                    if norm_url in global_seen_urls or norm_title in global_seen_titles:
                        continue
                    global_seen_urls.add(norm_url)
                    global_seen_titles.add(norm_title)
                    to_fetch.append(cand)

                def _fetch_one(cand_item: Dict[str, str]) -> Dict[str, Any]:
                    ft, c_status = _fetch_public_article_text(client, cand_item["url"])
                    art_id = f"news:{ticker}:{hashlib.sha1(cand_item['url'].encode('utf-8')).hexdigest()[:10]}"
                    return {
                        "id": art_id,
                        "ticker": ticker,
                        "company_name": company.name,
                        "title": cand_item["title"],
                        "source_name": cand_item["source_name"],
                        "source_url": cand_item["url"],
                        "published_at": cand_item["published_at"] or "unknown",
                        "rss_summary": cand_item["rss_summary"],
                        "article_text": ft,
                        "content_status": c_status,
                        "discovery_channel": cand_item["discovery_channel"],
                        "data_origin": "live",
                        "retrieved_at": _utc_now_iso(),
                    }

                if to_fetch:
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        fetched_records = list(pool.map(_fetch_one, to_fetch))
                    collected.extend(fetched_records)

            for record in collected:
                if record.get("content_status") == "full_text":
                    summary["full_text"] += 1
                else:
                    summary["metadata_only"] += 1
                _upsert_entry(
                    entries_by_id,
                    {
                        "id": record["id"],
                        "company_name": company.name,
                        "ticker": ticker,
                        "title": record["title"],
                        "source_url": record["source_url"],
                        "reporting_period_or_date": record["published_at"],
                        "doc_type": "news_article",
                        "local_path": f"data/news_articles/{ticker}.json#{record['id']}",
                        "ingestion_status": record["content_status"],
                        "data_origin": "live",
                        "source_name": record["source_name"],
                        "notes": f"Discovered via {record['discovery_channel']}; text chars: {len(record.get('article_text', ''))}",
                    },
                )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as fh:
                json.dump(collected, fh, indent=2, ensure_ascii=False)

            summary["total"] += len(collected)
            summary["per_company"][ticker] = {
                "count": len(collected),
                "full_text": sum(1 for a in collected if a.get("content_status") == "full_text"),
                "metadata_or_paywall": sum(1 for a in collected if a.get("content_status") != "full_text"),
            }
    summary["unique_urls"] = len(global_seen_urls)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect real FinSight initial datasets.")
    parser.add_argument(
        "--only",
        choices=["all", "yfinance", "filings", "news"],
        default="all",
        help="Collect only a specific dataset group.",
    )
    args = parser.parse_args()

    ensure_directories()
    store = SQLiteStore()
    manifest = load_manifest()
    entries_by_id: Dict[str, Dict[str, Any]] = {
        e["id"]: e for e in manifest.get("entries", []) if "id" in e
    }

    report: Dict[str, Any] = {}
    if args.only in ("all", "yfinance"):
        report["yfinance"] = collect_yfinance_snapshots(store, entries_by_id)
    if args.only in ("all", "filings"):
        report["filings"] = collect_sec_10k_filings(entries_by_id, filings_per_company=3)
    if args.only in ("all", "news"):
        report["news"] = collect_news_articles(entries_by_id, articles_per_company=20)

    manifest["schema_version"] = "1.0"
    manifest["entries"] = sorted(entries_by_id.values(), key=lambda x: (x.get("doc_type", ""), x.get("ticker", ""), x.get("id", "")))
    manifest_path = save_manifest(manifest)

    print("\n=== Dataset Collection Summary ===")
    print(json.dumps(report, indent=2))
    print(f"Manifest written to: {manifest_path} ({len(manifest['entries'])} total entries)")


if __name__ == "__main__":
    main()
