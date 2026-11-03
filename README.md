# RAG-Based AI Research Assistant

An AI-powered research assistant built using Retrieval-Augmented Generation (RAG). The system allows researchers and students to upload multiple academic papers in PDF format, ask natural language questions, and receive accurate answers strictly grounded in the retrieved passages—complete with source document names and page numbers.

## Tech Stack

- **Language:** Python 3.12+
- **PDF Extraction:** [PyMuPDF](https://pymupdf.readthedocs.io/)
- **Embeddings:** [Sentence Transformers](https://www.sbert.net/) (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Search:** [FAISS](https://github.com/facebookresearch/faiss) (`IndexFlatIP`)
- **Local LLM:** [Ollama](https://ollama.com/) with **Qwen3 4B** (`qwen3:4b`)
- **Frontend UI:** Streamlit (Planned for Milestone 5)
- **Testing:** pytest

---

## Project Structure

```text
ai-research-assistant/
│
├── backend/
│   ├── main.py             # FastAPI entrypoint with lifespan startup restoration
│   ├── schemas.py          # Pydantic request/response models
│   ├── routers/
│   │   ├── documents.py    # Document upload, indexing, and semantic search endpoints
│   │   └── query.py        # Grounded RAG question-answering endpoint
│   └── services/
│       ├── vector_store.py # Persistent FAISS vector store service
│       └── query.py        # RAG query service coordinating retrieval and generation
│
├── data/
│   ├── demo/               # Sample demonstration PDFs
│   ├── uploads/            # Temporary storage for uploaded PDFs
│   └── faiss_index/        # Serialized FAISS vector index & metadata snapshots
│
├── examples/
│   └── rag_pipeline_demo.py # Complete end-to-end question-answering CLI demo
│
├── src/
│   ├── __init__.py         # Package exports
│   ├── config.py           # Configuration parameters
│   ├── pdf_loader.py       # Page-by-page text extraction with 1-based page metadata
│   ├── chunker.py          # Sliding-window chunker with page tracking & lineage
│   ├── embedder.py         # SentenceTransformer dense embeddings (384-d, L2-normalized)
│   ├── vector_store.py     # FAISS vector store manager (IndexFlatIP cosine similarity)
│   └── rag_engine.py       # Grounded RAG engine connecting FAISS to Ollama & Qwen3 4B
│
├── tests/
│   ├── __init__.py
│   ├── test_pdf_loader.py             # Unit tests for PDF parsing and error handling
│   ├── test_chunker.py                # Unit tests for text chunking and metadata preservation
│   ├── test_embedder.py               # Unit tests for embedding generation
│   ├── test_vector_store.py           # Unit tests for FAISS indexing and retrieval
│   ├── test_rag_engine.py             # Unit, e2e, and live integration tests for RAG engine
│   ├── test_api_documents.py          # Tests for document upload and deletion APIs
│   ├── test_api_embeddings.py         # Tests for standalone embedding generation API
│   ├── test_api_indexing.py           # Tests for document indexing and semantic search APIs
│   ├── test_vector_store_service.py   # Tests for VectorStoreService
│   ├── test_vector_store_persistence.py # Tests for atomic persistence and restoration
│   ├── test_api_query.py              # Tests for grounded RAG query API and citations
│   └── test_backend_integration.py    # Complete end-to-end backend integration tests
│
├── requirements.txt        # Project dependencies (including ollama)
└── README.md               # Project documentation
```

---

## Milestone 4: RAG Engine with Ollama & Qwen3 4B

### What the RAG Engine Does

The `RAGEngine` connects document retrieval to local text generation in a clean, decoupled architecture:

```
[User Question]
       │
       ▼
[Embedder] ────────────► Generates 384-dimensional query vector
       │
       ▼
[FAISS Vector Store] ──► Retrieves Top-K most similar text chunks
       │
       ▼
[Retrieved Sources] ───► Preserves document, 1-based page, and similarity scores
       │
       ▼
[Grounded Prompt] ─────► Injects context passages with strict grounding instructions
       │
       ▼
[Ollama (Qwen3 4B)] ───► Local LLM produces factual answer attributing sources
       │
       ▼
[Python Validator] ────► Verifies and maps citations against real chunks (Anti-Fabrication)
       │
       ▼
[RAGResponse] ─────────► Returns answer + verified citation provenance metadata
```

### Key Design & Grounding Principles

1. **Strict Context Grounding:** The system prompt explicitly instructs the model to answer using *only* the supplied document passages and to state clearly when the passages do not contain sufficient evidence.
2. **Citation Provenance & Anti-Fabrication:** The model is never trusted to invent filenames, page numbers, or citations. Citations are referenced using stable markers like `[Source 1]`, `[Source 2]`. Python code validates and maps these markers exclusively to genuine `RetrievedSource` objects from FAISS. Any hallucinated file names or out-of-range references are ignored.
3. **Graceful Handling of Empty State:** If the vector store contains no documents or retrieval yields zero matches, the engine returns an honest, grounded message without wasting compute on an LLM call.
4. **Configurable Parameters:** Model name (default `qwen3:4b`), temperature (default `0.0`), top-k retrieval count (default `5`), and generation parameters (e.g., `num_predict`) are fully configurable.

---

## Milestone 5: FastAPI Backend & Vector Store Persistence

The system provides a high-performance FastAPI backend service managing document uploads, text extraction, semantic chunking, dense vector embeddings, and persistent similarity search.

### Vector Store Persistence Architecture (Milestone 5.5.3)

To ensure that indexed academic papers and metadata survive backend restarts, `VectorStoreService` implements an atomic, versioned snapshot persistence architecture:

```text
data/faiss_index/
├── CURRENT                     # Atomic text pointer storing active generation ID
└── snapshots/
    └── snapshot-<timestamp_ns>/
        ├── index.faiss         # Native binary FAISS IndexFlatIP index
        └── metadata.json       # Validated JSON ledger of documents and chunks
```

#### Key Persistence Features & Guarantees

1. **Native FAISS & JSON Ledger:** Native binary serialization via `faiss.write_index()` and `faiss.read_index()` paired with human-readable, schema-validated JSON (`metadata.json`). Python `pickle` is strictly avoided.
2. **Atomic Pointer Publication:** New snapshots are written and thoroughly validated in isolated snapshot directories before publication. Publication is achieved atomically on the same filesystem by writing to a temporary file (`CURRENT.tmp`) and swapping it with `CURRENT` using `os.replace()`.
3. **Write-Through Auto-Saving with Rollback:** Ingesting documents via `POST /api/documents/{filename}/index` automatically persists a new snapshot. If snapshot persistence or publication fails, all in-memory changes (FAISS vectors and chunk metadata) are rolled back to the previous consistent state.
4. **Startup Restoration (FastAPI Lifespan):** When the FastAPI backend boots up, the modern `lifespan(app: FastAPI)` context manager automatically detects the active snapshot, validates schema and dimension compatibility, and restores vectors, chunk lineage, and document tracking ledgers into memory before accepting incoming requests.
5. **Fail-Fast Integrity Verification:** If `CURRENT` points to missing, corrupted, or dimension-incompatible index files, startup fails fast with a explicit `RuntimeError` rather than silently discarding state.
6. **Snapshot Pruning & Backup Retention:** Conservative snapshot cleanup retains the active snapshot plus one previous backup snapshot (`KEEP_PREVIOUS_SNAPSHOTS = 1`), preventing unbounded disk growth while preserving rollback recovery options.
7. **Cleared State Persistence:** Calling `clear()` on the service persists an empty snapshot to disk so that cleared documents remain cleared after a backend restart. Full disk reset can be performed via `service.purge_disk()`.

#### Deployment Notice (Single-Worker Requirement)

> [!IMPORTANT]
> The internal `threading.Lock` protects concurrent requests across worker threads within a **single Python process** (e.g., standard FastAPI/Uvicorn deployment or Starlette worker threads).
> In a multi-worker deployment (`uvicorn main:app --workers N`), worker processes do not share process memory; concurrent index mutations across independent workers require a centralized vector database or distributed lock. For production deployments with this architecture, run a single Uvicorn worker process.

### Grounded RAG Query API (Milestone 5.6)

The RAG Query API (`POST /api/query`) connects semantic vector retrieval directly to local LLM generation, providing grounded answers strictly substantiated by retrieved passages from uploaded and indexed PDFs.

#### API Endpoint

`POST /api/query`

**Request Body (`QueryRequest`):**
```json
{
  "question": "What is quantum entanglement and how does it relate to Bell inequalities?",
  "top_k": 5
}
```

- `question` (string, required): Non-empty, non-whitespace user question.
- `top_k` (integer, optional, default: 5, range: 1–100): Number of relevant document chunks to retrieve for LLM synthesis.

**Response Body (`QueryResponse`):**
```json
{
  "question": "What is quantum entanglement and how does it relate to Bell inequalities?",
  "answer": "Quantum entanglement is a physical phenomenon where pairs of particles interact such that their quantum states cannot be described independently [Source 1]. This behavior violates classical local realism as demonstrated by Bell inequality experiments [Source 2].",
  "model": "qwen3:4b",
  "total_citations": 2,
  "citations": [
    {
      "source_id": "Source 1",
      "document": "quantum_mechanics.pdf",
      "source": "quantum_mechanics.pdf",
      "page_number": 3,
      "chunk_id": "quantum_mechanics.pdf_p3_c0",
      "chunk_index": 0,
      "text": "Quantum entanglement is a physical phenomenon...",
      "score": 0.8842
    },
    {
      "source_id": "Source 2",
      "document": "bell_tests.pdf",
      "source": "bell_tests.pdf",
      "page_number": 12,
      "chunk_id": "bell_tests.pdf_p12_c1",
      "chunk_index": 1,
      "text": "Violations of Bell inequalities demonstrate...",
      "score": 0.8219
    }
  ],
  "total_retrieved": 5,
  "retrieved_chunks": [ ... ]
}
```

#### Grounding & Citation Integrity Guarantees

1. **Strict Context Injection:** Passages retrieved from `VectorStoreService` are passed to `RAGEngine` with explicit source identifiers (`[Source 1]`, `[Source 2]`, ...).
2. **Anti-Fabrication Citation Resolution:** The LLM's citations are parsed and resolved strictly against the retrieved chunk set via `RAGEngine.resolve_citations()`. If the LLM produces a hallucinated citation (e.g. referencing `[Source 99]`), it is filtered out. Only verified sources with full provenance (document filename, 1-based page number, chunk ID, chunk index, text, and cosine similarity score) are returned.
3. **Graceful Empty State Handling:** When no documents have been indexed or no passages match the query, the API returns an honest grounded answer with 0 citations and 0 retrieved chunks without failing or invoking the LLM runtime.
4. **Resilient Error Responses:**
   - `400 / 422`: Empty/whitespace questions or invalid `top_k` parameter values.
   - `503 Service Unavailable`: Ollama service offline (`QueryOllamaConnectionError`) or requested model not pulled (`QueryOllamaModelNotFoundError`).
   - `500 Internal Server Error`: Unexpected internal generation, search, or embedding errors.

### Complete Backend Integration & End-to-End Workflow (Milestone 5.7)

The backend integrates document ingestion, semantic chunking, embedding generation, persistent vector search, and grounded LLM generation into a unified end-to-end pipeline:

```
[1. Upload PDF] ────────► Validates %PDF- header, file size <= 25MB, saves to data/uploads/
       │
[2. Extract & Chunk] ───► Page-by-page text extraction with sliding-window chunking
       │
[3. Generate Vectors] ──► 384-d L2-normalized embeddings via all-MiniLM-L6-v2
       │
[4. Index in FAISS] ────► Atomic insertion into IndexFlatIP and versioned disk snapshot
       │
[5. Semantic Search] ───► Top-K cosine similarity retrieval over chunk embeddings
       │
[6. RAG Query API] ─────► Grounded answer generation via Qwen3 4B + citation verification
       │
[7. Document Deletion] ─► Removes PDF from disk and evicts vectors from FAISS + disk snapshot
       │
[8. Restart Recovery] ──► FastAPI lifespan automatically restores index snapshot on startup
```

#### Complete API Endpoint Reference

| Method | Endpoint | Request Model | Response Model | Description |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `dict` | Service health status and version |
| `POST` | `/api/documents/upload` | `multipart/form-data` | `UploadResponse` (201) | Upload and validate PDF document |
| `GET` | `/api/documents` | — | `DocumentListResponse` (200) | List all uploaded documents with metadata |
| `DELETE` | `/api/documents/{filename}` | — | `DeleteResponse` (200) | Delete document and evict chunks from vector store |
| `POST` | `/api/documents/{filename}/process` | Query params | `ProcessDocumentResponse` (200) | Extract text and compute overlapping chunks |
| `POST` | `/api/documents/{filename}/embed` | Query params | `DocumentEmbedResponse` (200) | Generate vector embeddings for validation |
| `POST` | `/api/documents/{filename}/index` | Query params | `DocumentIndexResponse` (200) | Index document into FAISS & save disk snapshot |
| `GET` | `/api/documents/index/status` | — | `IndexStatusResponse` (200) | Diagnostic counts and indexed document list |
| `POST` | `/api/documents/search` | `SearchRequest` (JSON) | `SearchResponse` (200) | Semantic similarity search over indexed chunks |
| `POST` | `/api/query` | `QueryRequest` (JSON) | `QueryResponse` (200) | Grounded question-answering with citations |

#### Document Deletion & Vector Store Consistency

Deleting a document via `DELETE /api/documents/{filename}`:
1. Deletes the physical PDF file from `data/uploads/`.
2. Automatically evicts the document's vector embeddings from `FAISSVectorStore` (`IndexFlatIP.remove_ids()`).
3. Prunes chunk metadata while preserving relative index alignment.
4. Updates the document ledger and persists a new atomic snapshot to disk.
5. Enables immediate re-uploading and re-indexing of the same filename without `409 Conflict` errors.

#### Running the Backend Server

Start the FastAPI application with Uvicorn:
```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Interactive OpenAPI documentation will be accessible at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

## Setting Up Ollama & Qwen3 4B

### 1. Verify Ollama Installation

Check that Ollama is installed on your system:
```bash
ollama --version
```
If not installed, download it from [https://ollama.com/download](https://ollama.com/download).

### 2. Verify or Download Qwen3 4B

Check which models are currently available:
```bash
ollama list
```

If `qwen3:4b` is not listed, download it:
```bash
ollama pull qwen3:4b
```

### 3. Ensure the Ollama Service Is Running

On Windows, Ollama typically runs in the system tray. If starting manually:
```bash
ollama serve
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/aryan-acharya/RAG-Based-AI-Research-Assistant.git
cd RAG-Based-AI-Research-Assistant
```

### 2. Set up virtual environment
```bash
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Running Tests

### Standard Unit & End-to-End Tests (No live LLM or network required)

All unit and mocked end-to-end tests run fast and offline:
```bash
pytest
```
*Expected: 205 passed, 3 skipped.*

### Running the Live Ollama Integration Test

To test live generation with your local Ollama `qwen3:4b` instance:

On Windows (PowerShell):
```powershell
$env:RUN_LIVE_OLLAMA_TESTS="1"
pytest -k "test_live_ollama"
```

On Linux/macOS:
```bash
RUN_LIVE_OLLAMA_TESTS=1 pytest -k "test_live_ollama"
```

---

## Running a Manual Question-Answering Demo

A complete end-to-end CLI demonstration is provided in `examples/rag_pipeline_demo.py`. It extracts pages from a sample PDF, chunks them, computes embeddings, indexes them in FAISS, and queries the local Ollama `qwen3:4b` model:

```bash
# Default demo question:
python examples/rag_pipeline_demo.py

# Or ask a custom question:
python examples/rag_pipeline_demo.py "What is a qubit?"
```

---

## Roadmap & Milestones

- [x] **Milestone 1:** Project setup, virtual environment, and PyMuPDF document loader with page tracking.
- [x] **Milestone 2:** Text chunking strategy preserving document and page metadata.
- [x] **Milestone 3:** Sentence Transformers embeddings & FAISS vector database.
- [x] **Milestone 4:** Local Ollama (Qwen3 4B) prompt engineering and grounded RAG pipeline.
- [x] **Milestone 5.1–5.5:** FastAPI backend, document management, indexing API, and atomic vector store persistence.
- [x] **Milestone 5.6:** Grounded RAG Query API with verified citation resolution (`POST /api/query`).
- [x] **Milestone 5.7:** Complete backend integration and end-to-end validation.
- [ ] **Milestone 5.8:** Streamlit web application with multi-PDF upload and citation inspector.
- [ ] **Milestone 6:** Evaluation, benchmarking, and advanced retrieval (hybrid search / re-ranking).
