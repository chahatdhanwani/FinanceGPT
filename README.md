# FinSight — Agentic Financial Research & Analysis Platform

FinSight is an end-to-end agentic financial research assistant built with **Python 3.11**, **LangGraph**, **Google Gemini**, **FastAPI**, **Streamlit**, **yfinance**, **PyMuPDF**, **Sentence Transformers**, **FAISS**, **Pandas/NumPy**, and **ReportLab**.

Unlike a conventional chatbot or fixed RAG pipeline, FinSight autonomously understands user intent, selects only the tools required for a query, executes deterministic financial calculations, verifies results through a **mandatory verification node**, and generates evidence-backed financial analysis with downloadable **Markdown** and **PDF** reports.

---

## Problem Statement

Financial research requires combining structured numerical statements, dense annual filings (Form 10-K), and qualitative news—while avoiding LLM arithmetic hallucinations, ungrounded citations, and silent comparisons across mismatched fiscal calendars or currencies. FinSight solves this with strict separation of concerns:

- **One LangGraph orchestrator** dynamically routes across **exactly four specialised tools**.
- **Deterministic Python/Pandas/NumPy** performs all financial math and risk threshold checks.
- **Local Sentence Transformers + FAISS** provides \$0-cost semantic retrieval with confidence gating.
- **A mandatory verification node** audits every calculation, period alignment, currency, and citation before final synthesis.

---

## Core Features

- **Structured Financial Data (`yfinance` + SQLite TTL Cache):** Dynamic retrieval for **25 major US companies across 8 industries** (Technology: `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `META`; Financial Services: `JPM`, `BAC`, `GS`, `V`; Healthcare: `JNJ`, `UNH`, `PFE`; Energy: `XOM`, `CVX`, `COP`; Automotive: `TSLA`, `F`; Retail: `AMZN`, `WMT`, `COST`; Consumer Goods: `PG`, `KO`; Industrials: `CAT`, `BA`, `GE`) plus any valid ticker over the last 3 annual reporting periods and 3-year weekly stock prices.
- **Deterministic Financial Calculations (11 Metrics, Industry-Aware):** Revenue growth (YoY & CAGR), Gross/Operating/Net margins, Debt-to-Equity, Current Ratio, ROE, ROA, Interest Coverage, Free Cash Flow, and DSCR (omitted transparently when debt repayment inputs are absent), plus multi-company comparisons and 6 heuristic risk indicators. Automatically marks `current_ratio` and `gross_profit_margin` as `not_applicable` for banks/financial institutions with unclassified balance sheets.
- **Grounded 10-K RAG Pipeline:** PyMuPDF extraction, LangChain `RecursiveCharacterTextSplitter`, local `all-MiniLM-L6-v2` embeddings, persistent FAISS `IndexFlatIP` (**`40,006` chunks across `69` SEC EDGAR Form 10-K filings**), metadata filtering, calibrated confidence gating (`0.50`), and substantive query-term overlap checks. Supports frontend PDF uploads.
- **SSRF-Safe News Research:** Curated public news corpus (**`500` unique articles**, `20` per company across all `25` companies: `205` `full_text` + `295` `metadata_only` RSS entries), optional public RSS discovery, SSRF-protected URL ingestion, zero paywall bypassing, and fact vs. opinion tagging.
- **Mandatory Verification & Traceability:** Deterministic pre-synthesis checks (recomputes ratios, flags fiscal calendar/currency mismatches, verifies citation IDs, routes targeted retries up to `MAX_RETRIES=2`) plus a post-synthesis audit (`audit_final_response`) checking final LLM-generated URLs and numerical claims against verified tool outputs. Bounded exponential backoff (`invoke_with_backoff`) handles transient `503`/`504`/`429` API spikes.
- **Interactive Fintech Dashboard & Export:** Streamlit + Plotly UI with Company Overview KPIs, interactive charts, Research Chat, expandable Agent Execution Trace, Citations, and backend Markdown/PDF export.

---

## Architecture & Agent Workflow

### System Architecture

```mermaid
flowchart LR
    U["User Query / PDF / URL"] --> FE["Streamlit Frontend<br/>(frontend/app.py)"]
    FE -- "HTTP + JSON" --> BE["FastAPI Backend<br/>(backend/routes.py)"]
    BE --> LG["LangGraph Orchestrator<br/>(agents/workflow.py)"]
    subgraph Tools["Four Specialised Tools"]
        T1["financial_data<br/>(yfinance + SQLite Cache)"]
        T2["financial_calculator<br/>(Pandas / NumPy)"]
        T3["document_retrieval<br/>(PyMuPDF + MiniLM + FAISS)"]
        T4["news_research<br/>(Corpus + RSS + Safe Fetch)"]
    end
    LG <--> Tools
    LG --> VER["Mandatory Verification Node<br/>(agents/verification.py)"]
    VER -- "Retry if failed &<br/>retries < MAX_RETRIES" --> LG
    VER -- "Pass or retries exhausted" --> GEN["Final Response Synthesis"]
    GEN --> BE
    BE --> EXP["Backend Export<br/>(Markdown & ReportLab PDF)"]
    BE --> DB[("SQLite Store<br/>(data/finsight.db)")]
    BE --> FE
```

### LangGraph Workflow

```mermaid
stateDiagram-v2
    [*] --> parse_context
    parse_context --> agent_reason
    agent_reason --> execute_tools: tool_calls requested (iter < 6)
    agent_reason --> verify: no tool calls needed
    execute_tools --> agent_reason
    verify --> agent_reason: failed & retry_count < 2
    verify --> generate_response: passed or retries exhausted
    generate_response --> [*]
```

---

## Datasets & Manifest

All **600** dataset entries are tracked in [`data/dataset_manifest.json`](data/dataset_manifest.json) with `data_origin: "live"` (no fabricated data):

- **Structured Statements (`25` entries):** Retrieved live via `yfinance` for all `25` companies across 8 industries (last 3 annual periods).
- **SEC EDGAR Form 10-K Filings (`69` PDFs, `40,006` chunks indexed in FAISS):** Downloaded from official SEC EDGAR (`3` filings each for `22` companies; `1` each for `JPM`, `BAC`, and `GS` because frequent `424B2` structured-note filings push older 10-Ks beyond the first 3 EDGAR submission archive pages). Original SEC URLs are preserved, and citations distinguish local converted PDF page numbers from original SEC filing pagination.
- **Public Financial News (`500` unique articles, `20` per company):** Globally deduplicated across all `25` companies (`205` `full_text` extracted via `trafilatura`, `295` `metadata_only` Google News RSS entries; zero paywalls bypassed).

Re-run dataset collection anytime with:

```bash
.venv/bin/python scripts/collect_datasets.py
```

---

## Installation & Setup (macOS)

1. **Install Python 3.11 and create a virtual environment:**

```bash
brew install python@3.11
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2. **Configure environment variables:**

```bash
cp .env.example .env
```

Edit `.env` locally and set `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) (free tier, no billing required). The default `GEMINI_MODEL=gemini-3.5-flash-lite` is verified free-tier eligible and resilient; you can switch to any supported Flash model listed in your AI Studio account.

3. **Collect datasets (optional if already populated):**

```bash
python scripts/collect_datasets.py
```

---

## Startup Commands

Start the **FastAPI backend** in terminal 1:

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the **Streamlit frontend** in terminal 2:

```bash
.venv/bin/streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

---

## Verification, Testing & Actual Evaluation Results

### Automated Test Suite (`pytest`)

- **Offline unit & integration suite:** `.venv/bin/pytest tests/ -m "not live" -v` → **36 passed, 0 failed** (covers all 11 calculations, bank `not_applicable` handling, RAG chunking/filtering/confidence & lexical gating, SSRF blocking, verification retries, post-synthesis audit & bounded correction, LangGraph workflow, and FastAPI endpoints/exports).
- **Live `yfinance` tests:** `.venv/bin/pytest tests/test_financial_data.py -m live -v` → **2 passed, 0 failed** (AAPL/MSFT retrieval, SQLite cache hit, invalid ticker handling).

### Evaluation Results (Offline Scripted vs. Live Gemini — Reported Separately)

1. **Expanded Scripted Offline Benchmark (`evaluation/evaluate.py --mode offline`, 50 queries across all 8 industries):**
   - *Setup:* Uses deterministic scripted tool selection (`OfflineEvalLLM`) paired with the **real** local FAISS RAG index (`40,006` chunks), **real** `500`-article local news corpus, **real** Pandas/NumPy calculator, and **real** verification node.
   - **Task Completion Rate:** **`98.0%` (`49/50`)** *(honest miss: `Q49` fictional JPM cryptocurrency query matched `"cryptocurrency"` in JPM's real 10-K)*
   - **Tool Selection Accuracy:** **`100.0%` (`50/50`)**
   - **Citation Correctness Rate:** **`100.0%` (`50/50`)**
   - **Verification Alignment Rate:** **`96.0%` (`48/50`)**
   - **Average Latency / Cost:** **`261.8 ms`** | **`\$0.00`**

2. **Live Cross-Industry Gemini Suite (`evaluation/results/eval_live_cross_industry.json`, 6 queries on `gemini-3.5-flash-lite`):**
   - *Setup:* Tested `Q33` (`AAPL` vs `JPM`), `Q34` (`XOM` vs `CVX`), `Q38` (`BAC` bank ratios), `Q41` (`JPM` 10-K), `Q43` (`PFE` 10-K), and `Q47` (`JNJ`/`UNH` news).
   - **Tool Selection / Pre-Verification / Citation Audit / Numerical Audit:** **`100.0%` (`6/6`)** across all four metrics (`unmatched=[]`, `\$0.00` cost).

3. **Earlier 20-Query Live Baseline & 7-Query Bounded-Correction Re-Check (`gemini-3.5-flash-lite`):**
   - 20-query live run (`Q01`–`Q20`): `100%` task completion (`20/20`), `100%` tool selection, `100%` citation audit, `65.0%` (`13/20`) initial numerical audit (`31.6s` avg latency, `\$0.00` free-tier cost).
   - After adding `abs(f)` outflow matching and bounded 1-pass correction (`eval_live_recheck_7queries.json`), **`6/7`** re-evaluated queries passed `numbers_verified=True` (raising combined standing to **`19/20` = `95.0%`**; `Q18` flagged remaining filtered figures via verification notice).

3. **Live Browser E2E Test (`http://localhost:8501`):**
   - Tested Research Chat (`Compare Apple and Microsoft...`), verified `Verification: PASSED | Retries: 0 | Duration: 12338 ms`, interactive Plotly comparison chart, populated `Agent Execution Trace` (`9,937` in / `2,253` out tokens), `Source Citations`, and `finsight_report.md` / PDF export.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture and design rationale.
- [docs/TECHNICAL_WALKTHROUGH.md](docs/TECHNICAL_WALKTHROUGH.md) — Module-by-module internals and full traced query example.
- [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) — 2-minute STAR pitch, architectural trade-offs, and 40 technical interview Q&As.

---

## Known Limitations & Future Improvements

- `yfinance` relies on unofficial Yahoo Finance endpoints; `debt_repayment` is often unavailable in cash flows, causing DSCR to be omitted transparently.
- Converted 10-K PDFs preserve full text and page citations cleanly, but lose native HTML table grid borders.
- Free-tier Gemini models have strict RPM/RPD quotas and occasional `503` demand spikes.
- Future improvements: SEC XBRL structured line-item cross-checking, hybrid BM25 + dense retrieval, and streaming token output in Streamlit.
