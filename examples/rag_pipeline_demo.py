"""Minimal End-to-End RAG Pipeline Demonstration Script.

Demonstrates the complete question-answering workflow:
1. Load PDF pages (using PyMuPDF)
2. Split pages into overlapping text chunks (preserving page & document metadata)
3. Generate dense vector embeddings (using Sentence Transformers)
4. Index and retrieve top matching chunks (using FAISS)
5. Generate a grounded answer (using local Ollama with Qwen3 4B)
6. Inspect verified citation provenance

Usage:
    python examples/rag_pipeline_demo.py
"""

from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pymupdf

from src.chunker import chunk_text
from src.embedder import Embedder
from src.pdf_loader import load_pdf
from src.rag_engine import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    RAGEngine,
    RAGResponse,
)
from src.vector_store import FAISSVectorStore


def create_sample_pdf(pdf_path: Path) -> Path:
    """Creates a sample 2-page research PDF for demonstration purposes."""
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        "Title: Fundamentals of Quantum Computing\n\n"
        "Page 1 Overview:\n"
        "Quantum computing harnesses quantum mechanics to perform calculations exponentially faster "
        "than classical supercomputers for specific problem classes. The fundamental unit is the qubit, "
        "which can exist in a superposition of states |0> and |1> simultaneously.",
        fontsize=12,
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "Page 2 - Quantum Entanglement and Algorithms:\n"
        "Quantum entanglement occurs when pairs of qubits become linked such that the state of one "
        "instantaneously dictates the state of another, regardless of physical separation. Algorithms "
        "such as Shor's algorithm provide polynomial-time prime factorization, posing potential threats "
        "to classical RSA encryption.",
        fontsize=12,
    )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def main() -> None:
    print("=" * 70)
    print("  AI Research Assistant - RAG Pipeline End-to-End Demo")
    print("=" * 70)

    # 1. Prepare sample PDF
    demo_dir = Path("data") / "demo"
    sample_pdf_path = demo_dir / "sample_quantum_paper.pdf"
    if not sample_pdf_path.exists():
        print(f"\n[1/5] Generating sample PDF at: {sample_pdf_path}")
        create_sample_pdf(sample_pdf_path)
    else:
        print(f"\n[1/5] Using existing sample PDF at: {sample_pdf_path}")

    # 2. Extract pages with metadata
    print("[2/5] Extracting PDF pages page-by-page...")
    pages = load_pdf(sample_pdf_path)
    print(f"      Loaded {len(pages)} page(s) from '{sample_pdf_path.name}'.")

    # 3. Chunk text
    print("[3/5] Chunking text while preserving document lineage...")
    chunks = chunk_text(pages, chunk_size=300, chunk_overlap=50)
    print(f"      Created {len(chunks)} chunk(s).")
    for c in chunks:
        print(f"      - ID: {c.chunk_id} | Page: {c.page_number} | Length: {len(c.text)} chars")

    # 4. Embed chunks & Index in FAISS
    print("\n[4/5] Generating embeddings and building FAISS vector store...")
    embedder = Embedder()
    vector_store = FAISSVectorStore(dimension=embedder.dimension)
    embeddings = embedder.embed_chunks(chunks)
    vector_store.add_chunks(chunks, embeddings)
    print(f"      Indexed {vector_store.total_chunks} chunk vector(s) into FAISS.")

    # 5. Initialize RAG Engine
    print("\n[5/5] Connecting RAG Engine to Ollama (default: qwen3:4b)...")
    rag = RAGEngine(
        vector_store=vector_store,
        embedder=embedder,
        model_name="qwen3:4b",
        temperature=0.0,
        top_k=2,
    )

    # Default demo question or user question
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "How does quantum entanglement work and what does Shor's algorithm do?"

    print(f"\nQuestion: '{question}'\n")
    print("Querying Ollama (generating grounded answer)...")

    try:
        response: RAGResponse = rag.answer_question(question)
    except OllamaConnectionError as exc:
        print(f"\n[!] Ollama Connection Error:\n    {exc}")
        return
    except OllamaModelNotFoundError as exc:
        print(f"\n[!] Model Error:\n    {exc}")
        return

    print("\n" + "=" * 70)
    print("  GENERATED ANSWER (Grounded in context):")
    print("=" * 70)
    print(response.answer)

    print("\n" + "=" * 70)
    print(f"  VERIFIED RETRIEVED SOURCES ({len(response.sources)} passages):")
    print("=" * 70)
    for src in response.sources:
        print(f"\n[{src.source_id}] - Document: {src.source} (Page {src.page_number})")
        print(f"       Chunk ID: {src.chunk_id}")
        print(f"       Similarity Score: {src.score:.4f}")
        print(f"       Text: {src.text.strip()}")

    if response.cited_sources:
        print("\n" + "=" * 70)
        print(f"  EXPLICITLY CITED SOURCES IN ANSWER ({len(response.cited_sources)}):")
        print("=" * 70)
        for c_src in response.cited_sources:
            print(f"- {c_src.source_id}: {c_src.source}, Page {c_src.page_number} ({c_src.chunk_id})")

    print("\n" + "=" * 70)
    print("Demo completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
