"""Tool 3: News Research Tool.

Retrieves qualitative context on recent company developments from:
1. The local curated public financial news corpus (`data/news_articles/`).
2. Live public news feeds (`yfinance` `.news` and public Google News RSS).
3. On-demand URL ingestion with strict SSRF protection and zero paywall bypassing.

Distinguishes reported facts from analyst commentary/opinions and preserves
article titles, publication dates, source URLs, and evidence snippets.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import feedparser
import httpx
import trafilatura
import yfinance as yf
from bs4 import BeautifulSoup

from backend.storage import upsert_manifest_entry
from config import DEMO_COMPANIES, settings

logger = logging.getLogger("finsight.tools.news_research")

OPINION_MARKERS = (
    "should buy",
    "to avoid",
    "opinion",
    "analyst",
    "expects",
    "predicts",
    "believes",
    "could ",
    "might ",
    "may ",
    "forecast",
    "bullish",
    "bearish",
    "rating",
    "price target",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_safe_public_url(url: str) -> Tuple[bool, str]:
    """Validate URL scheme and block private, loopback, link-local, and reserved IPs (SSRF protection)."""
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False, "Malformed URL."

    if parsed.scheme not in ("http", "https"):
        return False, f"Disallowed URL scheme '{parsed.scheme}'. Only http/https are permitted."
    if not parsed.hostname:
        return False, "URL is missing a hostname."

    hostname = parsed.hostname.lower()
    if hostname in ("localhost", "localhost.localdomain") or hostname.endswith(".local"):
        return False, f"Blocked internal hostname: {hostname}"

    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return False, f"Unable to resolve hostname: {hostname}"

    for info in addr_infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"Invalid resolved IP address: {ip_str}"
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            return False, f"Blocked non-public IP address ({ip_str}) for host {hostname}."
    return True, "ok"


def classify_fact_vs_opinion(text: str) -> str:
    """Heuristically label a snippet as `reported_fact` or `commentary_or_opinion`."""
    low = (text or "").lower()
    if any(marker in low for marker in OPINION_MARKERS):
        return "commentary_or_opinion"
    return "reported_fact"


def _load_local_articles(tickers: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    articles: List[Dict[str, Any]] = []
    if not settings.news_articles_dir.exists():
        return articles

    target_set = {t.strip().upper() for t in tickers if t and t.strip()} if tickers else None
    for json_file in sorted(settings.news_articles_dir.glob("*.json")):
        try:
            items = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            item_ticker = (item.get("ticker") or "").upper()
            if target_set and item_ticker and item_ticker not in target_set:
                continue
            articles.append(item)
    return articles


def _save_ingested_article(record: Dict[str, Any]) -> Path:
    ingested_path = settings.news_articles_dir / "ingested_urls.json"
    ingested_path.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict[str, Any]] = []
    if ingested_path.exists():
        try:
            existing = json.loads(ingested_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing = [a for a in existing if a.get("id") != record["id"]]
    existing.append(record)
    ingested_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return ingested_path


def remove_ingested_article(article_id: str) -> bool:
    """Remove a user-ingested article by ID from `ingested_urls.json`."""
    ingested_path = settings.news_articles_dir / "ingested_urls.json"
    if not ingested_path.exists():
        return False
    try:
        existing = json.loads(ingested_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    filtered = [a for a in existing if a.get("id") != article_id]
    if len(filtered) == len(existing):
        return False
    ingested_path.write_text(json.dumps(filtered, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


def _find_existing_ingested_url(url: str) -> Optional[Dict[str, Any]]:
    ingested_path = settings.news_articles_dir / "ingested_urls.json"
    if not ingested_path.exists():
        return None
    norm = url.strip().rstrip("/")
    try:
        existing = json.loads(ingested_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    for item in existing:
        if str(item.get("source_url", "")).strip().rstrip("/") == norm:
            return item
    return None


def ingest_news_url(
    url: str,
    ticker: Optional[str] = None,
    company_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Safely fetch, extract, and store a publicly accessible financial news URL."""
    safe, reason = is_safe_public_url(url)
    if not safe:
        return {"status": "blocked", "error": reason, "source_url": url}

    existing_art = _find_existing_ingested_url(url)
    if existing_art:
        return {"status": "duplicate", "reused": True, "article": existing_art}

    clean_ticker = (ticker or "").strip().upper()
    resolved_company = company_name or (DEMO_COMPANIES[clean_ticker].name if clean_ticker in DEMO_COMPANIES else clean_ticker or "General")

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) FinSight/1.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    try:
        # Disable automatic redirects and validate every redirect hop against SSRF
        with httpx.Client(headers=headers, timeout=15.0, follow_redirects=False) as client:
            current_url = url.strip()
            resp = None
            for _ in range(4):
                ok_hop, hop_reason = is_safe_public_url(current_url)
                if not ok_hop:
                    return {"status": "blocked", "error": hop_reason, "source_url": current_url}
                resp = client.get(current_url)
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    current_url = str(resp.url.join(resp.headers["location"]))
                    continue
                break
    except Exception as exc:
        return {"status": "error", "error": f"Request failed: {exc}", "source_url": url}

    if resp is None:
        return {"status": "error", "error": "No response received.", "source_url": url}

    if resp.status_code in (401, 402, 403, 451):
        return {
            "status": "paywalled_or_restricted",
            "error": f"Access restricted (HTTP {resp.status_code}). FinSight does not bypass paywalls or access controls.",
            "source_url": str(resp.url),
        }
    if resp.status_code >= 400:
        return {
            "status": "error",
            "error": f"HTTP {resp.status_code} fetching URL.",
            "source_url": str(resp.url),
        }

    ctype = resp.headers.get("content-type", "").lower()
    if "text/html" not in ctype and "application/xhtml" not in ctype:
        return {
            "status": "error",
            "error": f"Unsupported content type: {ctype}",
            "source_url": str(resp.url),
        }
    if len(resp.content) > 5 * 1024 * 1024:
        return {"status": "error", "error": "Article exceeds 5 MB size cap.", "source_url": str(resp.url)}

    soup = BeautifulSoup(resp.text, "html.parser")
    page_title = (soup.title.string.strip() if soup.title and soup.title.string else "") or str(resp.url)
    extracted_text = (trafilatura.extract(resp.text, include_comments=False, include_tables=False) or "").strip()

    content_status = "full_text" if len(extracted_text) >= 250 else "metadata_only"
    final_url = str(resp.url)
    article_id = f"news:{clean_ticker or 'GEN'}:{hashlib.sha1(final_url.encode('utf-8')).hexdigest()[:10]}"

    record = {
        "id": article_id,
        "ticker": clean_ticker,
        "company_name": resolved_company,
        "title": page_title[:240],
        "source_name": urlparse(final_url).hostname or "web",
        "source_url": final_url,
        "published_at": "retrieved_" + datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "rss_summary": "",
        "article_text": extracted_text[:15000],
        "content_status": content_status,
        "discovery_channel": "manual_url",
        "data_origin": "live",
        "retrieved_at": _utc_now_iso(),
    }
    _save_ingested_article(record)
    upsert_manifest_entry(
        {
            "id": article_id,
            "company_name": resolved_company,
            "ticker": clean_ticker,
            "title": record["title"],
            "source_url": final_url,
            "reporting_period_or_date": record["published_at"],
            "doc_type": "news_article",
            "local_path": f"data/news_articles/ingested_urls.json#{article_id}",
            "ingestion_status": content_status,
            "data_origin": "live",
            "source_name": record["source_name"],
            "notes": f"Ingested via URL ({len(extracted_text)} chars).",
        }
    )
    return {"status": "ok", "article": record}


def _discover_live_rss(ticker: str, max_items: int = 5) -> List[Dict[str, Any]]:
    """Lightweight live discovery via yfinance `.news` and public Google News RSS."""
    found: List[Dict[str, Any]] = []
    try:
        raw = yf.Ticker(ticker).news or []
        for item in raw[:max_items]:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = content.get("title") or item.get("title") or ""
            canon = content.get("canonicalUrl") or {}
            url = canon.get("url") if isinstance(canon, dict) else content.get("link") or item.get("link") or ""
            provider = content.get("provider") or {}
            src = provider.get("displayName") if isinstance(provider, dict) else "Yahoo Finance"
            pub = content.get("pubDate") or ""
            summary = BeautifulSoup(content.get("summary") or "", "html.parser").get_text(" ", strip=True)
            if title and url:
                found.append(
                    {
                        "id": f"live:{ticker}:{hashlib.sha1(url.encode('utf-8')).hexdigest()[:10]}",
                        "ticker": ticker,
                        "company_name": DEMO_COMPANIES[ticker].name if ticker in DEMO_COMPANIES else ticker,
                        "title": title,
                        "source_name": src,
                        "source_url": url,
                        "published_at": pub or "recent",
                        "rss_summary": summary,
                        "article_text": summary,
                        "content_status": "rss_summary",
                        "data_origin": "live",
                    }
                )
    except Exception:
        pass

    if len(found) < max_items:
        try:
            q = f"{ticker} stock news"
            rss_url = f"https://news.google.com/rss/search?q={httpx.QueryParams({'q': q})['q']}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:max_items]:
                title = getattr(entry, "title", "").strip()
                link = getattr(entry, "link", "").strip()
                if title and link:
                    found.append(
                        {
                            "id": f"rss:{ticker}:{hashlib.sha1(link.encode('utf-8')).hexdigest()[:10]}",
                            "ticker": ticker,
                            "company_name": DEMO_COMPANIES[ticker].name if ticker in DEMO_COMPANIES else ticker,
                            "title": title,
                            "source_name": "Google News RSS",
                            "source_url": link,
                            "published_at": getattr(entry, "published", "") or "recent",
                            "rss_summary": BeautifulSoup(getattr(entry, "summary", ""), "html.parser").get_text(" ", strip=True),
                            "article_text": "",
                            "content_status": "rss_summary",
                            "data_origin": "live",
                        }
                    )
        except Exception:
            pass
    return found


def _score_article_relevance(article: Dict[str, Any], query_tokens: set[str], target_tickers: set[str]) -> float:
    title = (article.get("title") or "").lower()
    body = ((article.get("article_text") or "") + " " + (article.get("rss_summary") or "")).lower()
    art_ticker = (article.get("ticker") or "").upper()

    score = 0.0
    if target_tickers and art_ticker in target_tickers:
        score += 2.0
    for tok in query_tokens:
        if tok in title:
            score += 2.0
        elif tok in body:
            score += 0.6
    return score


def run_news_research_tool(
    query: str,
    tickers: Optional[Sequence[str]] = None,
    max_results: int = 5,
    discover_live: bool = False,
    article_ids: Optional[Sequence[str]] = None,
    selected_only: bool = False,
) -> Dict[str, Any]:
    """Retrieve relevant financial news evidence with titles, dates, URLs, and fact/opinion tags."""
    if selected_only or article_ids is not None:
        id_list = [str(aid) for aid in (article_ids or []) if aid]
        id_set = set(id_list)
        if not id_set:
            return {
                "status": "no_articles",
                "articles": [],
                "message": "No news articles were selected in Selected sources only mode.",
            }
        all_local = _load_local_articles(None)
        by_id = {a.get("id"): a for a in all_local if a.get("id") in id_set}
        ordered_candidates = [by_id[aid] for aid in id_list if aid in by_id]
        if not ordered_candidates:
            return {
                "status": "no_articles",
                "articles": [],
                "message": "Selected news articles were not found in local storage.",
            }
        tokens = {
            tok
            for tok in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
            if tok not in {"the", "and", "for", "with", "what", "how", "why", "both", "these", "two"}
        }
        results: List[Dict[str, Any]] = []
        for idx, art in enumerate(ordered_candidates, start=1):
            rel = _score_article_relevance(art, tokens, set())
            text = (art.get("article_text") or art.get("rss_summary") or "").strip()
            c_status = art.get("content_status", "unknown")
            snippet = text[:3500] if text else "Full article text could not be extracted (metadata only)."
            results.append(
                {
                    "source_index": idx,
                    "id": art.get("id", ""),
                    "ticker": art.get("ticker", ""),
                    "company_name": art.get("company_name", ""),
                    "title": art.get("title", ""),
                    "source_name": art.get("source_name", ""),
                    "source_url": art.get("source_url", ""),
                    "published_at": art.get("published_at", "unknown"),
                    "content_status": c_status,
                    "evidence_type": classify_fact_vs_opinion(art.get("title", "") + " " + snippet),
                    "relevance_score": round(rel, 2),
                    "snippet": snippet,
                    "extraction_limitation": None if c_status == "full_text" and len(text) >= 200 else "Full article text unavailable; using extracted metadata/summary only.",
                }
            )
        return {
            "status": "ok",
            "articles": results,
            "guidance": "Use only these selected articles in their listed order. Disclose extraction limitations if any article is metadata_only.",
        }

    target_tickers = {t.strip().upper() for t in (tickers or []) if t and t.strip()}
    candidates = _load_local_articles(list(target_tickers) if target_tickers else None)

    if discover_live and target_tickers:
        existing_urls = {a.get("source_url") for a in candidates}
        for tk in target_tickers:
            for item in _discover_live_rss(tk, max_items=4):
                if item["source_url"] not in existing_urls:
                    candidates.append(item)
                    existing_urls.add(item["source_url"])

    if not candidates and target_tickers:
        # Try live discovery automatically for non-demo tickers not in local corpus
        for tk in target_tickers:
            candidates.extend(_discover_live_rss(tk, max_items=max_results))

    if not candidates:
        return {
            "status": "no_articles",
            "articles": [],
            "message": "No matching news articles found for the requested company/query.",
        }

    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", (query or "").lower())
        if tok
        not in {
            "the", "and", "for", "with", "what", "how", "why", "recent", "news", "about",
            "does", "make", "money", "company", "overview", "business", "model", "tell",
            "revenue", "streams", "funding", "earnings", "financial", "latest",
        }
    }

    # Extract capitalized entity phrases (e.g. "Battery Smart", "Zerodha") when no ticker is targeted
    entity_phrases = [
        p.lower()
        for p in re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", query or "")
        if p.lower() not in {"what", "how", "why", "tell", "about", "does", "india", "the", "and", "for", "explain"}
        and len(p) >= 4
    ]

    scored: List[Tuple[float, Dict[str, Any]]] = []
    seen_urls = set()
    for art in candidates:
        url = art.get("source_url", "")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        rel = _score_article_relevance(art, tokens, target_tickers)
        if rel < 2.0:
            continue
        if not target_tickers and entity_phrases:
            haystack = ((art.get("title") or "") + " " + (art.get("article_text") or "") + " " + (art.get("rss_summary") or "")).lower()
            if not any(ent in haystack for ent in entity_phrases):
                continue
        scored.append((rel, art))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_items = scored[:max_results]
    if not top_items:
        return {
            "status": "no_articles",
            "articles": [],
            "message": "No relevant financial news articles matched the requested company/query.",
        }

    results: List[Dict[str, Any]] = []
    for rel, art in top_items:
        text = art.get("article_text") or art.get("rss_summary") or ""
        snippet = text[:700].strip()
        results.append(
            {
                "id": art.get("id", ""),
                "ticker": art.get("ticker", ""),
                "company_name": art.get("company_name", ""),
                "title": art.get("title", ""),
                "source_name": art.get("source_name", ""),
                "source_url": art.get("source_url", ""),
                "published_at": art.get("published_at", "unknown"),
                "content_status": art.get("content_status", "unknown"),
                "evidence_type": classify_fact_vs_opinion(art.get("title", "") + " " + snippet),
                "relevance_score": round(rel, 2),
                "snippet": snippet,
            }
        )

    return {
        "status": "ok" if results else "no_articles",
        "articles": results,
        "guidance": "Distinguish reported facts from commentary/opinion; do not present speculation as confirmed causation.",
    }
