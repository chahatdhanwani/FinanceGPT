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
- **Grounded 10-K RAG Pipeline:** PyMuPDF extraction, LangChain `RecursiveCharacterTextSplitter`, local `all-MiniLM-L6-v2` embeddings, persistent FAISS `IndexFlatIP` (`4,236` chunks across 10 Form 10-K filings), metadata filtering, and calibrated confidence gating (`0.50`). Supports frontend PDF uploads.
- **SSRF-Safe News Research:** Curated public news corpus (`25` entries / `20` unique URLs across the 5 demo companies), optional public RSS discovery, and on-demand URL ingestion that blocks private/loopback/internal IPs and never bypasses paywalls.
- **Mandatory Verification & Traceability:** Recomputes ratios, flags fiscal calendar/currency mismatches, verifies citation IDs, and routes targeted retries up to `MAX_RETRIES=2`.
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

Edit `.env` locally and set `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey) (free tier, no billing required). Keep `GEMINI_MODEL=gemini-3.8-flash` (or switch to another Flash model listed in your AI Studio account).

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

- **Offline unit & integration suite:** `.venv/bin/pytest tests/ -m "not live" -v` → **33 passed, 0 failed** (covers all 11 calculations, edge cases, RAG chunking/filtering/confidence gating, SSRF blocking, verification retries, LangGraph workflow, and FastAPI endpoints/exports).
- **Live `yfinance` tests:** `.venv/bin/pytest tests/test_financial_data.py -m live -v` → **2 passed, 0 failed** (AAPL/MSFT retrieval, SQLite cache hit, invalid ticker handling).

### 32-Query Evaluation Suite (`evaluation/test_queries.json`)

- **Offline Benchmark (`--mode offline`, real FAISS RAG + real local news + real Pandas/NumPy calculator + real mandatory verification node, scripted tool-calling LLM):**
  - Total Queries: `32` across 11 categories
  - Tool Selection Accuracy: **`100.0%` (`32/32`)**
  - Verification Alignment Rate: **`100.0%` (`32/32`)**
  - Citation Correctness Rate: **`100.0%` (`32/32`)**
  - Task Completion Rate: **`96.88%` (`31/32`)** — *Honest miss:* `Q27` (an intentionally unanswerable query about a fictional Apple division) scored above the `0.50` cosine threshold on `all-MiniLM-L6-v2` due to overlapping `"Apple's 10-K"` phrasing.
  - Average Latency: **`181.7 ms`**
  - Actual API Cost: **`$0.00`**
- **Live Gemini Check (`verify_gemini_model()` + `--mode live --limit 2`):**
  - Model availability check confirmed `gemini-3.8-flash` is available on the configured key.
  - Live `generate_content` calls during peak load returned transient `503 UNAVAILABLE` / `504 DEADLINE_EXCEEDED` on the free tier; `GEMINI_MODEL` remains configurable in `.env` for switching models or retrying during off-peak windows.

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
