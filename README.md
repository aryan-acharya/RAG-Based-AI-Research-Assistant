# RAG-Based AI Research Assistant

An AI-powered research assistant built using Retrieval-Augmented Generation (RAG). The system allows researchers and students to upload multiple academic papers in PDF format, ask natural language questions, and receive accurate answers strictly grounded in the retrieved passages—complete with source document names and page numbers.

## Tech Stack

- **Language:** Python 3.12+
- **PDF Extraction:** [PyMuPDF](https://pymupdf.readthedocs.io/)
- **Embeddings:** Sentence Transformers
- **Vector Search:** FAISS (Facebook AI Similarity Search)
- **Local LLM:** Ollama (Qwen3 4B)
- **Frontend UI:** Streamlit
- **Testing:** pytest

---

## Project Structure

```text
ai-research-assistant/
│
├── data/
│   ├── uploads/            # Temporary storage for uploaded PDFs
│   └── faiss_index/        # Serialized FAISS vector index & metadata
│
├── src/
│   ├── __init__.py
│   ├── config.py           # Configuration parameters (future milestones)
│   ├── pdf_loader.py       # Page-by-page text extraction with metadata
│   ├── chunker.py          # Sliding-window chunker with page tracking (WIP)
│   ├── embedder.py         # Embedding generation wrapper (WIP)
│   ├── vector_store.py     # FAISS vector store manager (WIP)
│   └── rag_engine.py       # Ollama LLM prompt & response pipeline (WIP)
│
├── tests/
│   ├── __init__.py
│   └── test_pdf_loader.py  # Unit tests for PDF parsing and error handling
│
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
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

### 4. Run tests
```bash
pytest -v
```

---

## Roadmap & Milestones

- [x] **Milestone 1:** Project setup, virtual environment, and PyMuPDF document loader with page tracking.
- [x] **Milestone 2:** Text chunking strategy preserving document and page metadata.
- [ ] **Milestone 3:** Sentence Transformers embeddings & FAISS vector database.
- [ ] **Milestone 4:** Local Ollama (Qwen3 4B) prompt engineering and grounded RAG pipeline.
- [ ] **Milestone 5:** Streamlit web application with multi-PDF upload and citation inspector.
- [ ] **Milestone 6:** Vector store persistence and evaluation.
