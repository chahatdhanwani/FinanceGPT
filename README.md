# FinanceGPT — Agentic Financial Research & Analysis Platform

FinanceGPT is an agentic extension of my original **FinanceGPT Research Tool** — an end-to-end financial research application built with **Python 3.11**, **LangGraph**, **Google Gemini**, **FastAPI**, **Streamlit**, **yfinance**, **PyMuPDF**, **Sentence Transformers**, **FAISS**, **Pandas/NumPy**, and **ReportLab**.

Unlike a conventional chatbot or fixed RAG pipeline, FinanceGPT dynamically classifies user intent, invokes only the tools required for a query, delegates all financial arithmetic to deterministic Python/Pandas/NumPy functions, validates results through a **mandatory verification node**, and synthesizes grounded responses with expandable citations, execution traces, and downloadable Markdown/PDF reports.

---

## Problem Statement

Financial research requires combining structured numerical statements, dense SEC Form 10-K filings, and qualitative news developments while avoiding LLM arithmetic errors, ungrounded citations, and silent comparisons across mismatched fiscal calendars or currencies. FinanceGPT enforces strict separation of concerns:

- **LLM** handles intent routing, tool selection, and grounded synthesis.
- **Python / Pandas / NumPy** performs all 11 financial ratios, trend analyses, and heuristic risk checks.
- **Local `all-MiniLM-L6-v2` + FAISS** handles confidence-gated semantic retrieval over 10-K filings and uploaded PDFs.
- **Mandatory LangGraph Verification Node** validates availability, calculation integrity, period/currency alignment, and citation traceability before final output.

---

## Key Features

- **Single-Agent LangGraph Orchestrator with 4 Specialised Tools:** `financial_data`, `financial_calculator`, `document_retrieval`, and `news_research`, plus a fast direct path for conceptual finance questions (`general_concept`).
- **Dynamic Company Name & Ticker Resolution:** Resolves natural company names (e.g., *Netflix*, *Morgan Stanley*, *Spotify*, *Reliance Industries*, *Berkshire Hathaway*) via cached `yfinance.Search` equity filtering, with disambiguation across exchanges and private-company fallback.
- **Scoped Source Research:** Supports both unrestricted research (`All available sources`) and strict `Selected sources only` mode across user-uploaded PDFs and ingested news URLs (including non-financial articles).
- **Mandatory Deterministic Verification:** Recomputes ratios, flags fiscal year-end and currency mismatches, checks citation URLs and numerical claims in prose, and runs bounded retries when evidence is missing.
- **Interactive Dashboards & Exports:** Clean Streamlit workspace (`Research`, `Companies`, `Sources`), Plotly financial & comparison charts (separating `%` profitability from `x` multiples), and Markdown/PDF report exports.

---

## Architecture & Workflow

```mermaid
flowchart LR
    U["User Query / PDF / URL"] --> FE["Streamlit Frontend<br/>(frontend/app.py)"]
    FE -- "HTTP + JSON" --> BE["FastAPI Backend<br/>(backend/routes.py)"]
    BE --> LG["LangGraph Orchestrator<br/>(agents/workflow.py)"]
    LG -- "general_concept fast path" --> GEN["Final Response Synthesis"]
    subgraph Tools["Four Specialised Tools"]
        T1["financial_data<br/>(yfinance + SQLite Cache)"]
        T2["financial_calculator<br/>(Pandas / NumPy)"]
        T3["document_retrieval<br/>(PyMuPDF + MiniLM + FAISS)"]
        T4["news_research<br/>(Corpus + RSS + Safe Fetch)"]
    end
    LG <--> Tools
    LG --> VER["Mandatory Verification Node<br/>(agents/verification.py)"]
    VER -- "Retry if failed &<br/>retries < MAX_RETRIES" --> LG
    VER -- "Pass or retries exhausted" --> GEN
    GEN --> BE
    BE --> EXP["Backend Export<br/>(Markdown & ReportLab PDF)"]
    BE --> DB[("SQLite Store")]
    BE --> FE
```

### LangGraph State Transitions

```mermaid
stateDiagram-v2
    [*] --> parse_context
    parse_context --> generate_response: general_concept (no tools/verification)
    parse_context --> agent_reason: financial / RAG / news / scoped query
    agent_reason --> execute_tools: tool_calls requested (iter < 6)
    agent_reason --> verify: no tool calls needed
    execute_tools --> agent_reason
    verify --> agent_reason: failed & retry_count < 2
    verify --> generate_response: passed or retries exhausted
    generate_response --> [*]
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Language & Runtime | Python 3.11 |
| LLM & Orchestration | Google Gemini (`gemini-3.5-flash-lite` configurable via `.env`), LangGraph |
| RAG & Embeddings | LangChain text splitters, PyMuPDF (`pymupdf`), `all-MiniLM-L6-v2`, FAISS (`IndexFlatIP`) |
| Financial Data & Math | `yfinance`, Pandas, NumPy |
| Backend & Exports | FastAPI, Pydantic, ReportLab (PDF), SQLite (WAL cache, sessions, traces) |
| Frontend & Charts | Streamlit, Plotly |
| Testing | Pytest (`49` offline unit/integration tests + `3` live `yfinance` tests) |

---

## Screenshots

### Research Workspace
![Research Workspace](docs/screenshots/research_page.png)

### Multi-Company Financial Comparison (`AAPL` vs `MSFT`)
![Financial Comparison](docs/screenshots/financial_comparison.png)

### Agent Execution Trace & Verification
![Agent Execution Trace](docs/screenshots/agent_execution.png)

### Companies Overview (`SPOT` — Statement vs. Market Currency Labels)
![Companies Dashboard](docs/screenshots/companies_page.png)

### Sources Management
![Sources Page](docs/screenshots/sources_page.png)

---

## Dataset Coverage & Reproducibility

The repository tracks public-source curated news articles (`data/news_articles/*.json`, 25 companies) and the dataset manifest (`data/dataset_manifest.json`). Large downloaded SEC Form 10-K PDFs, user-uploaded PDFs, FAISS vector indexes, and SQLite databases are excluded from version control and generated locally.

- **25 Companies Across 8 Industries:** Technology (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `META`), Financial Services (`JPM`, `BAC`, `GS`, `V`), Healthcare (`JNJ`, `UNH`, `PFE`), Energy (`XOM`, `CVX`, `COP`), Automotive (`TSLA`, `F`), Retail (`AMZN`, `WMT`, `COST`), Consumer Goods (`PG`, `KO`), and Industrials (`CAT`, `BA`, `GE`).
- **Reproducible Dataset Collection & Indexing:**
  ```bash
  .venv/bin/python scripts/collect_datasets.py
  ```
  This downloads available SEC EDGAR Form 10-K filings (respecting SEC `User-Agent` and rate limits), fetches `yfinance` financial statements, builds `data/dataset_manifest.json`, and indexes documents into `data/faiss_index/`.

---

## Evaluation & Test Results

Full methodology and metrics are documented in [docs/EVALUATION.md](docs/EVALUATION.md):

- **Offline Regression Suite (`.venv/bin/pytest tests/ -m "not live" -v`):** **49 passed, 0 failed**.
- **Live `yfinance` Tests (`.venv/bin/pytest tests/test_financial_data.py -m live -v`):** **3 passed, 0 failed**.
- **50-Query Scripted Offline Benchmark (`evaluation/evaluate.py --mode offline`):** **98.0% task completion (49/50)**, **100% tool selection (50/50)**, **100% citation correctness (50/50)**, **96.0% verification alignment (48/50)**, `261.8 ms` avg latency.
- **6-Query Live Cross-Industry Gemini Suite (`gemini-3.5-flash-lite`):** **100% (6/6)** across tool selection, pre-verification, citation audit, and numerical audit at `$0.00` free-tier cost.
- **15-Turn Live Browser UI Evaluation (`gemini-3.5-flash-lite`):** End-to-end latency reduced **49.2%** (`305.9s -> 155.5s`, `10.37s` avg), conceptual queries `1.26s`–`1.44s`, response verbosity `-71.4%`, token consumption `-38.0%`, and wasted retries `3 -> 0`.

---

## Installation & Startup (macOS / Linux)

1. **Create a Python 3.11 virtual environment and install dependencies:**
   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` (Google AI Studio free-tier key) and `SEC_USER_AGENT` in `.env`.

3. **Collect and index datasets (optional for fresh clone; required for 10-K RAG):**
   ```bash
   .venv/bin/python scripts/collect_datasets.py
   ```

4. **Start the FastAPI backend and Streamlit frontend:**
   ```bash
   # Terminal 1 — Backend
   .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

   # Terminal 2 — Frontend
   .venv/bin/streamlit run frontend/app.py --server.port 8501
   ```
   Open `http://localhost:8501` in your browser.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, state machine, and design rationale.
- [docs/TECHNICAL_WALKTHROUGH.md](docs/TECHNICAL_WALKTHROUGH.md) — Module-by-module implementation walkthrough and traced query example.
- [docs/EVALUATION.md](docs/EVALUATION.md) — Offline benchmark, live Gemini evaluation results, and regression test commands.

---

## Known Limitations

- `yfinance` uses unofficial Yahoo Finance endpoints; `debt_repayment` is often unavailable in cash flows, causing DSCR to be transparently omitted (`unavailable`).
- Converted Form 10-K PDFs preserve text and page citations cleanly, but lose native SEC HTML table borders.
- Free-tier Gemini models enforce strict RPM/RPD quotas and occasionally return transient `503` errors (handled via bounded exponential backoff).
