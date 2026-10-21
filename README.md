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
├── data/
│   ├── demo/               # Sample demonstration PDFs
│   ├── uploads/            # Temporary storage for uploaded PDFs
│   └── faiss_index/        # Serialized FAISS vector index & metadata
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
│   ├── test_pdf_loader.py  # Unit tests for PDF parsing and error handling
│   ├── test_chunker.py     # Unit tests for text chunking and metadata preservation
│   ├── test_embedder.py    # Unit tests for embedding generation
│   ├── test_vector_store.py# Unit tests for FAISS indexing and retrieval
│   └── test_rag_engine.py  # Unit, e2e, and live integration tests for RAG engine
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
*Expected: 55 passed, 1 skipped.*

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
- [ ] **Milestone 5:** Streamlit web application with multi-PDF upload and citation inspector.
- [ ] **Milestone 6:** Vector store persistence and evaluation.
