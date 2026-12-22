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

- **Structured Financial Data (`yfinance` + SQLite TTL Cache):** Dynamic retrieval for Apple (`AAPL`), Microsoft (`MSFT`), NVIDIA (`NVDA`), Amazon (`AMZN`), Tesla (`TSLA`), and any valid ticker over the last 3 annual reporting periods + 3-year weekly stock prices.
- **Deterministic Financial Calculations (11 Metrics):** Revenue growth (YoY & CAGR), Gross/Operating/Net margins, Debt-to-Equity, Current Ratio, ROE, ROA, Interest Coverage, Free Cash Flow, and DSCR (omitted transparently when debt repayment inputs are absent), plus multi-company comparisons and 6 heuristic financial risk indicators.
- **Grounded 10-K RAG Pipeline:** PyMuPDF extraction, LangChain `RecursiveCharacterTextSplitter`, local `all-MiniLM-L6-v2` embeddings, persistent FAISS `IndexFlatIP` (`4,236` chunks across 10 Form 10-K filings), metadata filtering, calibrated confidence gating (`0.50`), and substantive query-term overlap checks to block off-topic false positives. Supports frontend PDF uploads.
- **SSRF-Safe News Research:** Curated public news corpus (`25` entries / `20` unique URLs across the 5 demo companies), optional public RSS discovery, and on-demand URL ingestion that blocks private/loopback/internal IPs and never bypasses paywalls.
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

All dataset entries are tracked in [`data/dataset_manifest.json`](data/dataset_manifest.json) with `data_origin: "live"` (no fabricated data):

- **Structured Statements:** Retrieved live via `yfinance` for `AAPL`, `MSFT`, `NVDA`, `AMZN`, `TSLA` (last 3 annual periods; fiscal year-ends differ: Apple Sept, Microsoft June, NVIDIA Jan, Amazon/Tesla Dec).
- **SEC EDGAR Form 10-K Filings (10 PDFs, 1,132 total pages, 0 truncated):** Downloaded from official SEC EDGAR (`data.sec.gov` / `sec.gov/Archives/edgar/data/...`) and converted from official iXBRL HTML to clean paginated PDFs (`4,236` chunks indexed in FAISS). Original SEC URLs are preserved, and citations distinguish local converted PDF page numbers from original SEC filing pagination.
- **Public Financial News (25 entries, 20 unique URLs):** Collected from public `yfinance` news feeds and public article pages (`trafilatura`), with zero paywall bypassing.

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

- **Offline unit & integration suite:** `.venv/bin/pytest tests/ -m "not live" -v` → **34 passed, 0 failed** (covers all 11 calculations, edge cases, RAG chunking/filtering/confidence & lexical gating, SSRF blocking, verification retries, post-synthesis audit, LangGraph workflow, and FastAPI endpoints/exports).
- **Live `yfinance` tests:** `.venv/bin/pytest tests/test_financial_data.py -m live -v` → **2 passed, 0 failed** (AAPL/MSFT retrieval, SQLite cache hit, invalid ticker handling).

### Evaluation Results (Offline Scripted vs. Live Gemini — Reported Separately)

1. **Scripted Offline Benchmark (`evaluation/evaluate.py --mode offline`, 32 queries across 11 categories):**
   - *Setup:* Uses deterministic scripted tool selection (`OfflineEvalLLM`) paired with the **real** local FAISS RAG index (`4,236` chunks), **real** local news corpus, **real** Pandas/NumPy calculator, and **real** verification node.
   - **Task Completion Rate:** **`100.0%` (`32/32`)** (including `Q27` insufficient-evidence rejection)
   - **Tool Selection Accuracy:** **`100.0%` (`32/32`)**
   - **Citation Correctness Rate:** **`100.0%` (`32/32`)**
   - **Verification Alignment Rate:** **`96.88%` (`31/32`)** (`Q02` raw debt retrieval conservatively triggered a calculation check)
   - **Average Latency / Cost:** **`295.2 ms`** | **`$0.00`**

2. **Live End-to-End Gemini Suites (`gemini-3.5-flash-lite`, Before vs. After Audit & Prompt Refinements):**
   - *Before (`scripts/run_live_suite.py`, 6 real queries):*
     - **Tool Selection Accuracy:** `100.0%` (`6/6`) | **Pre-Synthesis Verification Pass:** `100.0%` (`6/6`)
     - **Post-Synthesis Citations Verified:** `83.33%` (`5/6`) *(caught truncated Yahoo URL slug)*
     - **Post-Synthesis Numbers Verified:** `50.0%` (`3/6`) *(flagged ISO date fragments in PDF filenames, day-of-month `21`/`26`/`27`, and `9.04`)*
     - **Avg Latency / Cost:** `15,216.7 ms` | `\$0.00` (free tier)
   - *After (Expanded 20-query Live Run: `evaluation/evaluate.py --mode live --limit 20`, covering `Q01`–`Q20` across data retrieval, ratio calc, 10-K doc QA, news research, company comparisons, and multi-step workflows):*
     - **Task Completion Rate:** **`100.0%` (`20/20`)**
     - **Tool Selection Accuracy:** **`100.0%` (`20/20`)**
     - **Pre-Synthesis Verification Alignment:** **`100.0%` (`20/20`)**
     - **Post-Synthesis Citations Verified:** **`100.0%` (`20/20`)** *(up from `83.33%`)*
     - **Post-Synthesis Numbers Verified:** **`65.0%` (`13/20`)** *(up from `50.0%`; remaining flags on `Q03`, `Q06`, `Q07`, `Q08`, `Q18`, `Q19`, `Q20` are logged in `evaluation/results/eval_live_20261222_164530.json` and surfaced via automated verification notices)*
     - **Avg Latency / Tokens / Cost:** **`31,597.4 ms`** *(includes bounded 503 retry backoffs)* | **`212,955` in / `32,565` out** | **`\$0.00`** (free tier; paid-tier reference estimate `\$0.0515`)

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
