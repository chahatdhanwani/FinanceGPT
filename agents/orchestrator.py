"""Gemini LLM orchestrator, model availability verifier, and 4-tool bindings."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from config import MODEL_REFERENCE_PRICING_PER_1M, settings
from tools.document_retrieval import run_document_retrieval_tool
from tools.financial_calculator import run_financial_calculation_tool
from tools.financial_data import resolve_company_ticker, run_financial_data_tool
from tools.news_research import run_news_research_tool

logger = logging.getLogger("finsight.agents.orchestrator")


def verify_gemini_model(api_key: Optional[str] = None, model_name: Optional[str] = None) -> Dict[str, Any]:
    """Verify the configured Gemini model is available before making generation calls."""
    key = (api_key or settings.gemini_api_key or "").strip()
    model = (model_name or settings.gemini_model or "").strip()
    if not key:
        return {
            "available": False,
            "model": model,
            "error": "GEMINI_API_KEY is not configured in .env.",
        }
    try:
        from google import genai

        client = genai.Client(api_key=key)
        available_names = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.replace("models/", "")
            available_names.append(short)
        is_found = model in available_names or f"models/{model}" in available_names
        if not is_found:
            flash_suggestions = [n for n in available_names if "flash" in n.lower()][:6]
            return {
                "available": False,
                "model": model,
                "error": f"Configured model '{model}' was not found in your Gemini API account. Available Flash models: {flash_suggestions}",
                "suggestions": flash_suggestions,
            }
        return {"available": True, "model": model}
    except Exception as exc:
        return {
            "available": False,
            "model": model,
            "error": f"Failed to verify Gemini model availability: {exc}",
        }


def get_gemini_llm(temperature: float = 0.1):
    """Instantiate ChatGoogleGenerativeAI using configured model & key."""
    if not settings.has_gemini_key:
        raise RuntimeError("GEMINI_API_KEY is not configured. Add it to your local .env file.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        timeout=60,
        max_retries=1,
    )


def invoke_with_backoff(
    runnable: Any,
    messages: Any,
    max_attempts: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 15.0,
) -> Any:
    """Invoke an LLM runnable with bounded exponential backoff on transient 503/504/429 errors."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).upper()
            is_transient = any(code in msg for code in ("503", "504", "429", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED"))
            if not is_transient or attempt == max_attempts:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1))) + random.uniform(0.1, 0.6)
            logger.warning("Transient Gemini error on attempt %d/%d (%s). Retrying in %.1fs...", attempt, max_attempts, str(exc)[:100], delay)
            time.sleep(delay)
    raise last_exc  # pragma: no cover


def extract_token_usage(ai_message: Any) -> Dict[str, int]:
    """Extract input and output token counts from a LangChain AIMessage."""
    in_tok = 0
    out_tok = 0
    usage_meta = getattr(ai_message, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        in_tok = int(usage_meta.get("input_tokens", 0) or 0)
        out_tok = int(usage_meta.get("output_tokens", 0) or 0)
    else:
        resp_meta = getattr(ai_message, "response_metadata", {}) or {}
        um = resp_meta.get("usage_metadata") or {}
        in_tok = int(um.get("prompt_token_count", 0) or 0)
        out_tok = int(um.get("candidates_token_count", 0) or 0)
    return {"input_tokens": in_tok, "output_tokens": out_tok}


def estimate_cost_usd(input_tokens: int, output_tokens: int, model_name: Optional[str] = None) -> float:
    """Estimate reference paid-tier USD cost (free-tier API calls bill $0)."""
    m = (model_name or settings.gemini_model).strip()
    rates = MODEL_REFERENCE_PRICING_PER_1M.get(m, MODEL_REFERENCE_PRICING_PER_1M["default"])
    cost = (input_tokens / 1_000_000.0) * rates["input"] + (output_tokens / 1_000_000.0) * rates["output"]
    return round(cost, 6)


def build_agent_tools(shared_ctx: Dict[str, Any]):
    """Create the EXACT FOUR specialised tools bound to a per-run shared context."""

    @tool("financial_data")
    def financial_data_tool(tickers: List[str], periods: int = 3, include_price_history: bool = True) -> str:
        """Retrieve structured financial statements, profiles, and stock prices for one or more company tickers via yfinance."""
        if shared_ctx.get("scope_mode") == "selected":
            return "financial_data blocked: Selected sources only mode is active. Use only the selected PDFs/articles for factual claims and numerical inputs."
        resolved_tickers: List[str] = []
        for t in tickers or []:
            rt = resolve_company_ticker(t) or t.strip().upper()
            if rt and rt not in resolved_tickers:
                resolved_tickers.append(rt)
        res = run_financial_data_tool(
            tickers=resolved_tickers,
            periods=periods,
            include_price_history=include_price_history,
        )
        companies = res.get("companies", {})
        shared_ctx.setdefault("financial_data", {}).update(companies)
        for tk, cdata in companies.items():
            if cdata.get("valid"):
                shared_ctx.setdefault("source_references", {})[f"yfinance:{tk}"] = {
                    "id": f"yfinance:{tk}",
                    "type": "structured_financial_data",
                    "ticker": tk,
                    "title": f"{cdata.get('profile', {}).get('company_name', tk)} Financial Statements (yfinance)",
                    "source_url": cdata.get("source_url", f"https://finance.yahoo.com/quote/{tk}/financials"),
                    "period": ", ".join(cdata.get("reporting_periods", [])),
                }
        # Compact summary for LLM context window
        summary_lines = [f"financial_data status={res.get('status')} valid={res.get('valid_tickers')} invalid={res.get('invalid_tickers')}"]
        for tk, cdata in companies.items():
            if not cdata.get("valid"):
                summary_lines.append(f"- {tk}: INVALID ({cdata.get('error')})")
                continue
            prof = cdata.get("profile", {})
            periods_list = cdata.get("reporting_periods", [])
            summary_lines.append(
                f"- {tk} ({prof.get('company_name')}): currency={cdata.get('currency')}, periods={periods_list}, market_cap={prof.get('market_cap')}"
            )
            if periods_list:
                lp = periods_list[0]
                row = cdata.get("statements_by_period", {}).get(lp, {})
                summary_lines.append(
                    f"  Latest ({lp}): revenue={row.get('revenue')}, net_income={row.get('net_income')}, total_debt={row.get('total_debt')}, cash={row.get('cash_and_equivalents')}, equity={row.get('shareholder_equity')}"
                )
        return "\n".join(summary_lines)

    @tool("financial_calculator")
    def financial_calculator_tool(tickers: List[str], metrics: Optional[List[str]] = None) -> str:
        """Deterministically compute financial ratios, growth rates, trends, comparisons, and risk indicators for given tickers."""
        fin_map = shared_ctx.setdefault("financial_data", {})
        missing = [t.upper() for t in tickers if t.upper() not in fin_map]
        if missing:
            fetched = run_financial_data_tool(tickers=missing, periods=3, include_price_history=False)
            fin_map.update(fetched.get("companies", {}))

        subset = {t.upper(): fin_map[t.upper()] for t in tickers if t.upper() in fin_map}
        calc = run_financial_calculation_tool(subset, requested_metrics=metrics)
        shared_ctx["calculated_metrics"] = calc

        lines = [f"financial_calculator status={calc.get('status')}"]
        if calc.get("compatibility_warnings"):
            lines.append("Compatibility warnings: " + " | ".join(calc["compatibility_warnings"]))
        for tk, c_res in calc.get("companies", {}).items():
            if not c_res.get("valid"):
                lines.append(f"- {tk}: {c_res.get('error')}")
                continue
            lp = c_res.get("latest_period")
            lines.append(f"- {tk} (latest={lp}):")
            for m_name, m_obj in c_res.get("metrics_by_period", {}).get(lp, {}).items():
                lines.append(f"  * {m_name}: {m_obj.get('formatted_value')} [{m_obj.get('status')}]")
            if c_res.get("risk_indicators"):
                lines.append("  * Risk flags: " + "; ".join(r["explanation"] for r in c_res["risk_indicators"]))
        return "\n".join(lines)

    @tool("document_retrieval")
    def document_retrieval_tool(
        query: str,
        ticker: Optional[str] = None,
        doc_type: Optional[str] = None,
        reporting_period: Optional[str] = None,
        top_k: int = 5,
        uploaded_only: bool = False,
        prefer_latest: bool = False,
    ) -> str:
        """Search ingested Form 10-K filings and uploaded PDFs for relevant disclosures with page and source citations."""
        session_doc_ids = None
        if shared_ctx.get("scope_mode") == "selected":
            sel_pdfs = [
                s["id"]
                for s in (shared_ctx.get("selected_sources") or [])
                if s.get("doc_type") in ("uploaded_pdf", "10-K", "annual_report") and s.get("id")
            ]
            if not sel_pdfs:
                return "document_retrieval status=no_results sufficient_evidence=False: No PDFs were selected in Selected sources only mode."
            session_doc_ids = sel_pdfs
            doc_type = None
            ticker = None
        elif uploaded_only:
            doc_type = "uploaded_pdf"
            up_docs = shared_ctx.get("uploaded_docs") or []
            if up_docs:
                session_doc_ids = [d["doc_id"] for d in up_docs if d.get("doc_id")]

        res = run_document_retrieval_tool(
            query=query,
            ticker=ticker,
            doc_type=doc_type,
            reporting_period=reporting_period,
            top_k=top_k,
            doc_ids=session_doc_ids,
            prefer_latest=prefer_latest,
        )
        passages = res.get("passages", [])
        existing_docs = shared_ctx.setdefault("document_evidence", [])
        seen_ids = {d.get("chunk_id") for d in existing_docs}
        for p in passages:
            if p["chunk_id"] not in seen_ids:
                existing_docs.append(p)
                seen_ids.add(p["chunk_id"])
            shared_ctx.setdefault("source_references", {})[p["chunk_id"]] = {
                "id": p["chunk_id"],
                "type": "document_10k",
                "ticker": p.get("ticker", ""),
                "title": f"{p.get('document_name')} (PDF Page {p.get('pdf_page_number')})",
                "source_url": p.get("source_url", ""),
                "period": p.get("reporting_period", ""),
                "pdf_page_number": p.get("pdf_page_number"),
                "pagination_note": p.get("pagination_note", ""),
            }
        if not res.get("sufficient_evidence"):
            return f"document_retrieval status={res.get('status')} sufficient_evidence=False: {res.get('message')}"
        lines = [f"document_retrieval status=ok top_score={res.get('top_score')} passages={len(passages)}"]
        for p in passages:
            lines.append(
                f"- [{p['chunk_id']}] {p['document_name']} p.{p['pdf_page_number']} (score={p['similarity_score']}): {p['text'][:380]}"
            )
        return "\n".join(lines)

    @tool("news_research")
    def news_research_tool(
        query: str,
        tickers: Optional[List[str]] = None,
        max_results: int = 5,
        discover_live: bool = False,
    ) -> str:
        """Retrieve recent public financial news articles and press releases for qualitative business context."""
        sel_article_ids = None
        selected_only = False
        if shared_ctx.get("scope_mode") == "selected":
            selected_only = True
            discover_live = False
            sel_article_ids = [
                s["id"]
                for s in (shared_ctx.get("selected_sources") or [])
                if s.get("doc_type") == "news_article" and s.get("id")
            ]
            if not sel_article_ids:
                return "news_research status=no_articles: No news articles were selected in Selected sources only mode."

        res = run_news_research_tool(
            query=query,
            tickers=tickers,
            max_results=max_results,
            discover_live=discover_live,
            article_ids=sel_article_ids,
            selected_only=selected_only,
        )
        articles = res.get("articles", [])
        existing_news = shared_ctx.setdefault("news_evidence", [])
        seen_urls = {a.get("source_url") for a in existing_news}
        for a in articles:
            if a["source_url"] not in seen_urls:
                existing_news.append(a)
                seen_urls.add(a["source_url"])
            ref_id = a.get("id") or a["source_url"]
            shared_ctx.setdefault("source_references", {})[ref_id] = {
                "id": ref_id,
                "type": "news_article",
                "ticker": a.get("ticker", ""),
                "title": a.get("title", ""),
                "source_url": a.get("source_url", ""),
                "period": a.get("published_at", ""),
                "source_name": a.get("source_name", ""),
            }
        if not articles:
            return f"news_research status={res.get('status')}: {res.get('message')}"
        lines = [f"news_research status=ok articles={len(articles)}"]
        for a in articles:
            lines.append(
                f"- [{a['evidence_type']}] {a['title']} ({a['source_name']}, {a['published_at']}) URL={a['source_url']}\n  Snippet: {a['snippet'][:280]}"
            )
        return "\n".join(lines)

    return [financial_data_tool, financial_calculator_tool, document_retrieval_tool, news_research_tool]


COMPANY_NAME_TO_TICKER = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "nvidia": "NVDA",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "meta": "META",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "bank of america": "BAC",
    "goldman sachs": "GS",
    "goldman": "GS",
    "visa": "V",
    "johnson & johnson": "JNJ",
    "johnson and johnson": "JNJ",
    "unitedhealth": "UNH",
    "pfizer": "PFE",
    "exxon": "XOM",
    "exxon mobil": "XOM",
    "chevron": "CVX",
    "conocophillips": "COP",
    "tesla": "TSLA",
    "ford": "F",
    "amazon": "AMZN",
    "walmart": "WMT",
    "costco": "COST",
    "procter & gamble": "PG",
    "coca-cola": "KO",
    "coca cola": "KO",
    "caterpillar": "CAT",
    "boeing": "BA",
    "ge aerospace": "GE",
}

NON_TICKER_WORDS = {
    "USD", "EUR", "GBP", "SEC", "PDF", "LLM", "RAG", "CEO", "CFO", "IPO", "ROE",
    "ROA", "FCF", "ICR", "YOY", "AI", "US", "UK", "IT", "OR", "AND", "THE", "FOR",
    "VS", "Q1", "Q2", "Q3", "Q4", "FY", "API", "WHAT", "HOW", "WHY", "ARE", "ITS",
    "DSCR", "CAGR", "EBITDA", "EBIT", "GAAP", "FAISS", "SQL", "HTTP", "URL", "CSV",
}


def extract_tickers_and_intent(
    query: str,
    prior_tickers: Optional[List[str]] = None,
    has_uploaded_docs: bool = False,
    scope_mode: str = "all",
    selected_sources: Optional[List[Dict[str, Any]]] = None,
) -> tuple[List[str], str, bool]:
    """Deterministically extract company tickers, analysis intent, and upload scoping."""
    if scope_mode == "selected" and selected_sources:
        return [], "selected_sources_qa", False

    q_low = (query or "").lower()
    found: List[str] = []

    for name, tk in COMPANY_NAME_TO_TICKER.items():
        if re.search(rf"\b{re.escape(name)}\b", q_low) and tk not in found:
            found.append(tk)

    for tok in re.findall(r"\b[A-Z]{2,5}\b", query or ""):
        if tok not in NON_TICKER_WORDS and tok not in found:
            found.append(tok)

    uploaded_only = has_uploaded_docs and any(
        cue in q_low
        for cue in (
            "uploaded",
            "just uploaded",
            "these two documents",
            "these documents",
            "both documents",
            "the two documents",
        )
    )

    # Detect general/conceptual finance questions BEFORE carrying over prior_tickers
    conceptual_cues = (
        "what is ",
        "what are ",
        "explain ",
        "define ",
        "difference between",
        "meaning of ",
        "how does compound",
    )
    is_conceptual_phrasing = any(q_low.strip().startswith(c) or c in q_low for c in conceptual_cues)
    has_financial_entity_cue = any(
        w in q_low
        for w in (
            "tell me about ", "make money", "debt", "revenue", "margin", "ratio",
            "roe", "roa", "fcf", "free cash flow", "compare", "financial",
            "stock", "10-k", "annual report", "news", "profitability", "liquidity",
        )
    )

    # Dynamic yfinance.Search fallback for capitalized company names (e.g., Netflix, Morgan Stanley, Reliance Industries)
    _STOP_ENTITY_WORDS = {
        "What", "How", "Why", "Tell", "Compare", "Calculate", "Explain", "Summarize",
        "Summary", "Give", "Show", "Does", "Are", "Is", "The", "Its", "Both", "Selected",
        "Revenue", "Profit", "Debt", "Risk", "Risks", "Annual", "Report", "Recent",
        "News", "Compound", "Interest", "India", "Mars", "Mining", "Division",
    }
    if not (is_conceptual_phrasing and not has_financial_entity_cue):
        for phrase in re.findall(r"\b[A-Z][a-zA-Z0-9&.-]+(?:\s+[A-Z][a-zA-Z0-9&.-]+){0,3}\b", query or ""):
            if phrase in _STOP_ENTITY_WORDS or phrase.upper() in NON_TICKER_WORDS:
                continue
            if phrase.lower() in COMPANY_NAME_TO_TICKER or phrase.upper() in found:
                continue
            resolved = resolve_company_ticker(phrase)
            if resolved and resolved not in found:
                found.append(resolved)
    has_followup_pronoun = any(
        re.search(pat, q_low)
        for pat in (
            r"\bits\b",
            r"\btheir\b",
            r"\bthat company\b",
            r"\bthis company\b",
            r"\bboth companies\b",
            r"\bcompare that\b",
            r"\bcompare it\b",
            r"\bdoes it\b",
            r"\bhas it\b",
            r"\bis it\b",
        )
    )

    # Only carry forward prior_tickers for genuine follow-ups (pronouns/explicit follow-up cues),
    # NEVER for independent conceptual questions like "What is compound interest?"
    if prior_tickers and not uploaded_only:
        if has_followup_pronoun or (found and any(cue in q_low for cue in ("compare that", "compare it", "versus", " vs "))):
            for pt in prior_tickers:
                if pt not in found:
                    found.append(pt)

    # Intent classification
    if any(w in q_low for w in ("recipe", "weather", "capital of", "poem", "joke", "medical", "diagnose", "bypass paywall")):
        intent = "out_of_scope"
    elif uploaded_only:
        intent = "doc_qa"
    elif not found and not has_followup_pronoun and is_conceptual_phrasing:
        # Check if user is asking about a specific unknown company (e.g. "How does Zerodha make money?", "Tell me about Battery Smart")
        if any(w in q_low for w in ("tell me about ", "make money", "business model", "revenue model")):
            intent = "company_lookup"
        else:
            intent = "general_concept"
    elif len(found) >= 2 or any(w in q_low for w in ("compare", "comparison", "versus", " vs ")):
        intent = "comparison"
    elif any(w in q_low for w in ("risk", "liquidity", "coverage", "bankrupt", "solvency", "debt changed", "debt risk")):
        intent = "risk"
    elif any(w in q_low for w in ("10-k", "annual report", "filing", "disclosure", "item 1a", "md&a", "uploaded pdf")):
        intent = "doc_qa"
    elif any(w in q_low for w in ("news", "headline", "lawsuit", "acquisition", "recent development", "ceo")):
        intent = "news"
    elif any(w in q_low for w in ("margin", "ratio", "roe", "roa", "fcf", "free cash flow", "growth", "dscr", "current ratio", "debt")):
        intent = "ratio"
    elif not found and any(w in q_low for w in ("tell me about ", "make money")):
        intent = "company_lookup"
    else:
        intent = "financial_analysis"

    return found, intent, uploaded_only
