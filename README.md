# RAG-Based AI Research Assistant

A local-first, Retrieval-Augmented Generation (RAG) web application for uploading academic PDF research papers, indexing semantic passages in FAISS, and asking natural-language research questions answered by a local Ollama LLM (`qwen3:1.7b` default for 8 GB RAM laptops, with `qwen3:4b` selectable as fallback) with verified, anti-fabrication document and page citations.

---

## 1. Project Overview

Researchers and students frequently need to extract exact facts and cross-reference findings across multiple PDFs without risking hallucinated quotes or invented citations. This application pairs a Python/FastAPI RAG engine with a Next.js 15 web workspace:

- All PDF parsing, chunking, embedding generation, vector indexing, and LLM inference run **100% locally** on your machine.
- Every generated answer is constrained to retrieved document passages (`[Source 1]`, `[Source 2]`, ...), and citations are resolved exclusively against verified chunk metadata stored in FAISS (`filename`, `1-based page_number`, `chunk_id`, `score`, and passage text).
- When the uploaded documents do not contain enough evidence, the system explicitly reports insufficient information rather than guessing.

---

## 2. Key Features

- **PDF Upload & Validation:** Drag-and-drop PDF upload (`<= 25 MB`) with extension checks, `%PDF-` magic-header verification, PyMuPDF structural validation, empty/scanned PDF detection, atomic file publication, and duplicate prevention (`409 Conflict`).
- **Sliding-Window Chunking with Provenance:** Extracts text page-by-page using PyMuPDF and splits pages into 500-character overlapping chunks (100-character overlap) while preserving filename, 1-based page numbers, and chunk indices.
- **Semantic Vector Search & Persistent FAISS Index:** Generates 384-dimensional L2-normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` and stores them in FAISS `IndexFlatIP` (cosine similarity) with atomic versioned disk snapshots (`data/faiss_index/`) and automatic startup restoration.
- **Grounded AI Research Chat:** Interactive chat workspace supporting per-request model selection (`qwen3:1.7b`, `qwen3:4b`, `llama3.2:1b`), configurable Top-K retrieval (`2`, `3`, `5`), single-slot FIFO generation queueing with live queue/generation phase status, request cancellation (`AbortController`), duplicate-submission lock, recoverable error/timeout retry, formatted answers, expandable verified citation cards, and full retrieved-context inspection.
- **Live System & Memory Diagnostics:** `/api/diagnostics`, `/api/query/status`, and Settings UI reporting FastAPI health, FAISS document/chunk counts, Ollama reachability, installed models, host RAM / backend RSS telemetry, generation queue occupancy (`Max Concurrent: 1`), and an on-demand live generation probe.
- **Per-Stage Performance Telemetry:** Correlation-ID-tagged logging (`request_id`) and millisecond timing breakdowns (`validation_ms`, `embedding_ms`, `retrieval_ms`, `context_ms`, `ollama_roundtrip_ms`, `citation_ms`, `serialization_ms`) returned on `POST /api/query`.

---

## 3. Architecture

```text
┌─────────────────────────────┐         HTTP / JSON          ┌──────────────────────────────────┐
│   Next.js 15 Web Frontend   │ ◄──────────────────────────► │        FastAPI Backend           │
│  (/dashboard, /documents,   │   (CORS / local :8000)       │   backend/main.py (Single-Worker)│
│   /upload, /chat, /settings)│                              └───────────────┬──────────────────┘
└─────────────────────────────┘                                              │
                                         ┌───────────────────────────────────┴──────────────────────────────────┐
                                         ▼                                                                      ▼
                        ┌──────────────────────────────────┐                                   ┌─────────────────────────────────┐
                        │  Document & Vector Store Service │                                   │          Query Service          │
                        │  - PyMuPDF page text extraction  │                                   │  - Shared Embedder singleton    │
                        │  - 500-char / 100-overlap chunks │                                   │  - Thread-safe FAISS retrieval  │
                        │  - all-MiniLM-L6-v2 (384-d)      │                                   │  - Grounded prompt builder      │
                        │  - FAISS IndexFlatIP + snapshots │                                   │  - Ollama qwen3:4b inference    │
                        └──────────────────────────────────┘                                   │  - Anti-fabrication validator   │
                                                                                               └─────────────────────────────────┘
```

---

## 4. Complete Technology Stack

### Backend
- **Language:** Python 3.12+
- **API Framework:** FastAPI + Uvicorn
- **PDF Extraction:** PyMuPDF (`pymupdf`)
- **Embeddings:** Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`, 384-d)
- **Vector Store:** FAISS (`faiss-cpu`, `IndexFlatIP`)
- **Local LLM:** Ollama (`qwen3:1.7b` default, `qwen3:4b` optional fallback)
- **Testing:** `pytest` + `httpx` (`ASGITransport`)

### Frontend
- **Framework:** Next.js 15 (App Router) + React 19
- **Language:** TypeScript 5
- **Styling:** Tailwind CSS 4 (Dark Oxford-Blue theme)
- **Icons:** Lucide React
- **Testing & Linting:** Node.js built-in test runner (`node --test`), ESLint 9, `tsc --noEmit`

---

## 5. Repository Structure

```text
RAG-Based-AI-Research-Assistant/
├── backend/
│   ├── main.py                  # FastAPI entrypoint, lifespan index restoration, CORS, /health
│   ├── schemas.py               # Pydantic request/response models & validation constraints
│   ├── routers/
│   │   ├── documents.py         # Upload, list, process, embed, index, search, delete endpoints
│   │   └── query.py             # Grounded RAG query (/api/query) & diagnostics (/api/diagnostics)
│   └── services/
│       ├── vector_store.py      # Thread-safe FAISS IndexFlatIP service & atomic snapshots
│       └── query.py             # Orchestrated RAG query service with stage telemetry
├── src/
│   ├── pdf_loader.py            # Page-by-page PyMuPDF text extraction (1-based page numbers)
│   ├── chunker.py               # Sliding-window text chunker (500 chars / 100 overlap)
│   ├── embedder.py              # Cached SentenceTransformer wrapper + shared singleton helper
│   ├── vector_store.py          # Core FAISS vector store wrapper
│   └── rag_engine.py            # Ollama Qwen3 4B RAG engine, timeouts, citation resolver, diagnostics
├── frontend/
│   ├── app/
│   │   ├── dashboard/page.tsx   # Library metrics, recent documents, quick actions
│   │   ├── documents/page.tsx   # Document table, filter, index/chunk/delete, semantic search
│   │   ├── upload/page.tsx      # Drag-and-drop upload, auto-indexing, partial-failure retry
│   │   ├── chat/page.tsx        # Grounded AI Research Chat with timer, cancel, retry, citations
│   │   └── settings/page.tsx    # Real-time FastAPI, FAISS, and Ollama diagnostics
│   ├── components/              # Reusable layout, dashboard, documents, upload, and chat UI
│   ├── lib/                     # Typed API client (api.ts) and formatting utilities (utils.ts)
│   ├── types/api.ts             # TypeScript interfaces matching FastAPI schemas
│   └── __tests__/               # Frontend unit & contract tests
├── tests/
│   ├── conftest.py              # Test session isolation (protects data/faiss_index/)
│   ├── test_*.py                # Backend unit, API, persistence, diagnostics & e2e tests
├── data/
│   ├── uploads/                 # Uploaded PDF storage (gitignored except .gitkeep)
│   └── faiss_index/             # Serialized FAISS snapshots & CURRENT pointer (gitignored)
├── examples/
│   └── rag_pipeline_demo.py     # Standalone CLI demo script
├── .env.example                 # Backend environment variable placeholders
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

---

## 6. Prerequisites

- **Python:** 3.12 or higher
- **Node.js:** 18+ (verified with Node v24.11.1) and `npm`
- **Ollama:** Installed locally ([https://ollama.com/download](https://ollama.com/download)) with `qwen3:1.7b` pulled (and optionally `qwen3:4b` as a higher-parameter fallback)

---

## 7. Python Environment Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/aryan-acharya/RAG-Based-AI-Research-Assistant.git
   cd RAG-Based-AI-Research-Assistant
   ```
2. Create and activate a virtual environment (or use your Conda/Python 3.12 environment):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   On Linux/macOS:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Frontend Installation

```bash
cd frontend
npm install
```

---

## 9. Ollama Installation and Model Setup

1. Verify Ollama is installed:
   ```bash
   ollama --version
   ```
2. Pull the fast default local LLM (`qwen3:1.7b`, 1.4 GB — fits 100% in GPU VRAM on 8 GB RAM laptops) and optionally the `qwen3:4b` fallback:
   ```bash
   ollama pull qwen3:1.7b
   # Optional fallback model:
   # ollama pull qwen3:4b
   ```
3. Ensure the Ollama service is running (on Windows, Ollama normally runs in the system tray; otherwise start manually):
   ```bash
   ollama serve
   ```
4. Confirm the model is listed:
   ```bash
   ollama list
   ```

---

## 10. Environment Variables

### Backend (`.env.example` in repository root)
Optional environment variables (defaults work out of the box for local development):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama API base URL |
| `OLLAMA_MODEL` | `qwen3:1.7b` | Default Ollama model tag used for generation (`qwen3:4b` supported as fallback) |
| `OLLAMA_TIMEOUT_SECONDS` | `90.0` | Timeout for Ollama chat requests (`180s` auto-minimum when using `qwen3:4b` unless overridden) |
| `OLLAMA_NUM_PREDICT` | `384` | Max generated tokens per response (`1536` auto-minimum when using `qwen3:4b`) |
| `OLLAMA_NUM_CTX` | `2048` | Context window size passed to Ollama |
| `OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature for `QueryService` (avoids greedy Qwen3 loops while staying factual) |
| `OLLAMA_KEEP_ALIVE` | `5m` | Keeps model loaded in memory briefly between warm queries without pinning RAM long-term |
| `OLLAMA_THINK` | `auto` (`false` for `qwen3:1.7b`) | Optional boolean override (`true`/`false`) for Ollama `think` mode |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed CORS origins |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`INFO`, `DEBUG`, `WARNING`) |

### Frontend (`frontend/.env.example`)
Copy `frontend/.env.example` to `frontend/.env.local` if you need to customize the backend URL:
```env
NEXT_PUBLIC_BACKEND_URL=http://127.0.0.1:8000
```

---

## 11. Backend Startup

From the repository root (single worker recommended for in-memory FAISS consistency):

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Or run directly:
```bash
python backend/main.py
```
Interactive OpenAPI docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 12. Frontend Startup

From `frontend/`:

**Recommended for 8 GB RAM laptops (low-memory production server):**
```bash
npm run build
npm run start
```
Running the production server avoids Next.js dev-mode watchers and compilation memory spikes when sharing system RAM with Ollama.

For active UI development:
```bash
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser (automatically redirects to `/dashboard`).

---

## 13. API Endpoint Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Fast backend liveness check |
| `GET` | `/api/diagnostics` | Backend, FAISS vector store, host RAM / process RSS, queue, and Ollama readiness (`?test_generation=true`) |
| `GET` | `/api/query/status` | Live single-slot generation queue status (`active_generations`, `queued_requests`) and host memory snapshot |
| `POST` | `/api/documents/upload` | Upload and validate a PDF (`multipart/form-data`, max 25 MB) |
| `GET` | `/api/documents` | List uploaded PDFs with size, page count, and upload timestamp |
| `DELETE` | `/api/documents/{filename}` | Delete PDF from disk and evict its vectors from FAISS |
| `POST` | `/api/documents/{filename}/process` | Extract text and return chunking statistics |
| `POST` | `/api/documents/{filename}/embed` | Generate dense 384-d embeddings for diagnostics |
| `POST` | `/api/documents/{filename}/index` | Extract, chunk, embed, index into FAISS, and persist snapshot |
| `GET` | `/api/documents/index/status` | Return indexed document count, chunk count, and per-document counts |
| `POST` | `/api/documents/search` | Semantic vector similarity search (`query`, `top_k`) |
| `POST` | `/api/query` | Grounded RAG question answering with verified citations and timings |

---

## 14. How to Upload and Index a PDF

1. Open **Upload PDF** (`/upload`) from the sidebar.
2. Drag and drop a `.pdf` file (or click to browse; max 25 MB).
3. Keep **"Automatically extract text, embed, and index in FAISS after upload"** checked (or uncheck to store first and index later from `/documents`).
4. Click **Upload & Index Paper**. The UI shows separate progress for Step 1 (Upload) and Step 2 (FAISS Indexing).
5. If upload succeeds but indexing fails (e.g., scanned PDF or transient error), the UI displays an amber partial-success card with a **Retry Indexing** button.

---

## 15. How to Query Research Papers

1. Ensure at least one PDF shows **Indexed in FAISS** on `/documents` or `/dashboard`.
2. Open **AI Research Chat** (`/chat`).
3. Choose the model (`qwen3:1.7b` fast default, `qwen3:4b` fallback, or other installed models) and retrieval depth (`Top 2`, `Top 3` default, or `Top 5` chunks) in the header.
4. Type a question and press **Enter** (or click **Send**).
5. While waiting, `/chat` shows live queue vs generation status, an elapsed-time counter, and a **Cancel** button. Concurrent submissions are serialized cleanly in FIFO order without overloading RAM. If a request times out or fails, click **Retry Question** without retyping.

---

## 16. Citation Behavior

- Every retrieved chunk passed to Qwen3 is labeled `[Source 1]`, `[Source 2]`, etc.
- After generation, `resolve_citations()` in `src/rag_engine.py` validates bracketed source markers against the genuine retrieved chunks.
- Out-of-range markers (e.g., `[Source 99]`) and non-source labels (e.g., `[Table 1]`, `[Figure 2]`) are ignored.
- Each citation card in `/chat` displays the **verified document filename**, **1-based page number**, **cosine similarity percentage**, **chunk ID**, and **exact quoted passage text**.
- You can also expand **"View full retrieved context"** to inspect all retrieved chunks, even if not cited.

---

## 17. Running Backend Tests

Run the fast offline backend suite (mocked Ollama; isolated temporary directories so `data/faiss_index/` and `data/uploads/` are never touched):
```bash
pytest
```

---

## 18. Running Frontend Tests, Linting, Type Checks & Build

From `frontend/` (or using `--prefix frontend`):
```bash
npm test
npm run lint
npx tsc --noEmit
npm run build
```

---

## 19. Live Ollama Integration Testing

With Ollama running locally and `qwen3:1.7b` (and `qwen3:4b` if running all fallback live tests) installed:

On Windows (PowerShell):
```powershell
$env:RUN_LIVE_OLLAMA_TESTS="1"
pytest -k "test_live_ollama" -v
```
On Linux/macOS:
```bash
RUN_LIVE_OLLAMA_TESTS=1 pytest -k "test_live_ollama" -v
```

---

## 20. Common Errors and Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `Backend Offline` / `Failed to connect to backend server` | FastAPI server is not running on port 8000 | Start backend with `uvicorn backend.main:app --host 127.0.0.1 --port 8000` |
| `Could not connect to the Ollama language model service` (`503`) | Ollama daemon is not running | Start Ollama (`ollama serve`) and check `/settings` |
| `Language model '<model>' is not installed` (`503`) | Selected model has not been pulled | Run `ollama pull qwen3:1.7b` (or `ollama pull <model>`) |
| `Document contains no extractable text` (`400`) | PDF is scanned / image-only without OCR text layer | Use a text-based PDF or run OCR before uploading |
| `Ollama generation timed out` (`504`) | Large Top-K context or CPU-bound inference exceeded `OLLAMA_TIMEOUT_SECONDS` | Lower Top-K to `3`, click **Retry**, or raise `OLLAMA_TIMEOUT_SECONDS` |
| `ModuleNotFoundError: No module named 'fastapi'` or `'backend'` | Wrong Python interpreter or running outside repo root | Activate the environment with `requirements.txt` installed and run from repo root |

---

## 21. Performance Diagnostics & 8 GB RAM Benchmarks

- Each `POST /api/query` call logs stage timings under a correlation ID (e.g. `[cd0885001431]`) and returns `timings_ms` (`embedding_ms`, `retrieval_ms`, `queue_wait_ms`, `ollama_load_ms`, `ollama_prompt_eval_ms`, `ollama_eval_ms`, `ollama_roundtrip_ms`, `citation_ms`, `serialization_ms`) without logging private document contents.
- Measured local characteristics on an **8 GB RAM Windows laptop (~5.86 GB usable RAM)** indexing `sample_research_paper_rag_testing.pdf` (`num_ctx=2048`, `top_k=3`, `temperature=0.2`):

| Model | Memory Footprint | Cold Grounded Query Wall | Warm Grounded / Absent Gen | Citation Accuracy | Selected Role |
|---|---|---|---|---|---|
| **`qwen3:1.7b`** (`think=False`, `num_predict=384`) | **1.5 GB (100% GPU)** | `65.49 s` (`load=41.69s`, `gen=0.45s`) | **`0.17–0.45 s` gen** (`3.16–3.61 s` total) | Verified `[Source 1]` (grounded) & `0` citations (absent) | **Default fast model** |
| `llama3.2:1b` (`num_predict=384`) | 1.4 GB (100% GPU) | `31.59 s` (`load=12.56s`, `gen=0.25s`) | `0.20–0.25 s` gen | **Missed `[Source 1]` citation** on grounded question | Rejected for weak citations |
| `qwen3:4b` (`num_predict=1536`) | 3.2 GB (28% CPU / 72% GPU, RAM ~587 MB free) | `56.58 s` (`load=6.67s`, `gen=44.05s`) | `24.87–44.05 s` gen (`29.77 s` total absent) | Verified `[Source 1]` (grounded) & `0` citations (absent) | Optional fallback |

- **Top-K Retrieval Benchmark (`qwen3:1.7b` warm, `think=False`, `num_ctx=2048`, `num_predict=384`):**
  - `top_k=2`: `432` prompt tokens, `3.72 s` wall, `[Source 1]` verified
  - `top_k=3` (**selected default**): `524` prompt tokens, `3.16 s` wall (`17.0 ms` retrieval, `372.5 ms` gen), `[Source 1]` verified
  - `top_k=5`: `766` prompt tokens, `3.67 s` wall (`15.7 ms` retrieval, `569.1 ms` gen), `[Source 1]` verified
- **Low-Memory & Concurrency Architecture:**
  - Single-slot async FIFO `GenerationQueueManager` serializes Ollama requests (`max_concurrent_generations = 1`) so FAISS retrieval runs concurrently without loading parallel LLM contexts or exhausting RAM, and releases slots safely on timeout or client disconnect (`499`). In live concurrent two-query verification with `qwen3:1.7b`, both queries completed sequentially in **`18.98 s` total wall time** (`1.70 s` warm second-request Ollama roundtrip).
  - Shared SentenceTransformer `Embedder` singleton + `OPENBLAS_NUM_THREADS=1` / `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` prevent duplicate weight allocations and OpenBLAS buffer exhaustion (~`396 MB` backend RSS).
  - Frontend pauses Sidebar `/health` polling when tabs are hidden and uses `60s` intervals, polling `/api/query/status` only during active requests.

---

## 22. Known Limitations

- **Single-worker constraint:** `VectorStoreService` protects in-memory FAISS mutations with `threading.Lock` within a single Python worker. Multi-worker Uvicorn (`--workers > 1`) is not supported without an external vector database.
- **No OCR:** Scanned/image-only PDFs are rejected rather than OCR-processed.
- **Non-streaming Q&A:** `POST /api/query` returns the complete validated response once citation verification finishes; `/chat` shows an elapsed-time indicator and cancel option while waiting.
- **No multi-user auth:** Designed as a single-user local research workstation.

---

## 23. Completion Status and Roadmap

- [x] **Milestones 1–4:** PyMuPDF loader, metadata-preserving chunker, `all-MiniLM-L6-v2` embedder, FAISS `IndexFlatIP`, grounded Ollama Qwen3 4B RAG engine.
- [x] **Milestones 5.1–5.7:** FastAPI document management, indexing, semantic search, atomic disk snapshots, grounded query API, and end-to-end backend tests.
- [x] **Milestone 6.1:** Next.js 15 App Router frontend foundation (`/dashboard`, `/documents`, `/upload`, `/chat`, `/settings`).
- [x] **Milestone 6.2:** End-to-end audit, RAG pipeline instrumentation, `/api/diagnostics`, upload retry & partial-success flows, chat timer/cancel/retry & markdown citations, CORS/validation hardening, and test isolation.
- [x] **Milestone 6.3 (Current):** 8 GB RAM optimization — fair model & `top_k` benchmarks selecting `qwen3:1.7b` (`think=False`, `num_ctx=2048`, `num_predict=384`, `top_k=3`) with `qwen3:4b` fallback, single-slot async FIFO `GenerationQueueManager` (`/api/query/status`), client disconnect/timeout cleanup, RAM/RSS telemetry, BLAS thread caps, and Chat model selector & queue UX.
- [ ] **Future Roadmap:** Token-level SSE streaming with post-stream citation reconciliation, OCR fallback for scanned PDFs, and multi-collection / workspace filtering.
