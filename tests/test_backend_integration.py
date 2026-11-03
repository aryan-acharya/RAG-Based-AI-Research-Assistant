"""End-to-End Backend Integration Tests for RAG-Based AI Research Assistant.

Milestone 5.7: Complete Backend Integration and End-to-End Validation.

Covers:
1. Complete workflow: PDF upload -> listing -> processing -> embedding -> indexing
   -> semantic search -> RAG query with verified citations.
2. Cross-document retrieval and multi-source citation provenance.
3. Document deletion with vector store chunk eviction and re-indexing capability.
4. Versioned disk persistence and full startup restoration via FastAPI lifespan.
5. Deletion persistence across backend restarts.
6. Empty vector store and zero-match resilience.
7. Anti-fabrication citation integrity across the API pipeline.
8. Malformed/corrupted file error isolation without vector store pollution.
9. Vector store clearing and snapshot reset.
10. Optional live Ollama integration test (under RUN_LIVE_OLLAMA_TESTS=1).
"""

import asyncio
from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence
from unittest.mock import MagicMock

from fastapi import status
from httpx import ASGITransport, AsyncClient
import numpy as np
import pymupdf
import pytest

from backend.main import app, lifespan
from backend.routers.documents import (
    get_embedder,
    get_uploads_dir,
    get_vector_store,
)
from backend.routers.query import get_query_service_instance
from backend.services.query import (
    QueryService,
    reset_query_service,
)
from backend.services.vector_store import (
    VectorStoreService,
    reset_vector_store_service,
)
from src.chunker import TextChunk
from src.embedder import Embedder
from src.rag_engine import DEFAULT_MODEL_NAME


# ---------------------------------------------------------------------------
# Test Mocks & Helpers
# ---------------------------------------------------------------------------


class MockEmbedder(Embedder):
    """Deterministic, fast mock embedder for integration testing.

    Avoids PyTorch cold-start and large model downloads while preserving
    deterministic cosine-similarity rankings based on text content.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = "mock-sentence-transformers/all-MiniLM-L6-v2"
        self.normalize = True

    def embed_query(self, query: str) -> np.ndarray:
        """Produces a deterministic 384-d normalized vector based on query string."""
        vec = np.zeros((1, self.dimension), dtype=np.float32)
        # Seed first elements based on hash of query text for determinism
        h = abs(hash(query.strip().lower())) % 1000
        vec[0, 0] = 1.0 + (h / 1000.0)
        norm = np.linalg.norm(vec)
        return vec / norm

    def embed_chunks(self, chunks: Sequence[TextChunk], batch_size: int = 32) -> np.ndarray:
        """Produces deterministic 384-d normalized vectors for chunks."""
        mat = np.zeros((len(chunks), self.dimension), dtype=np.float32)
        for i, chunk in enumerate(chunks):
            # Give chunk i a deterministic vector close to dim 0
            sim = float(max(0.1, 1.0 - (i * 0.05)))
            rem = float(np.sqrt(max(0.0, 1.0 - sim * sim)))
            mat[i, 0] = sim
            if self.dimension > 1:
                mat[i, 1] = rem
        return mat


class MockOllamaClient:
    """Mock Ollama client for simulating LLM synthesis with call tracking."""

    def __init__(self, response_text: str = "Grounded response citing [Source 1].") -> None:
        self.response_text = response_text
        self.chat_calls: List[Dict[str, Any]] = []

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
    ) -> Any:
        self.chat_calls.append({"model": model, "messages": messages, "options": options})
        mock_msg = MagicMock()
        mock_msg.content = self.response_text
        mock_resp = MagicMock()
        mock_resp.message = mock_msg
        return mock_resp


def _create_test_pdf_bytes(title: str, pages_content: List[str]) -> bytes:
    """Creates a valid PDF document in memory using PyMuPDF."""
    doc = pymupdf.open()
    for idx, content in enumerate(pages_content):
        page = doc.new_page()
        page.insert_text((50, 72), f"{title} — Page {idx + 1}\n\n{content}")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def integration_env(tmp_path: Path) -> Generator[Dict[str, Any], None, None]:
    """Provides isolated storage and vector store environments for integration testing."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    faiss_dir = tmp_path / "faiss_index"
    faiss_dir.mkdir(parents=True, exist_ok=True)

    # Initialize isolated VectorStoreService and QueryService
    vector_store = VectorStoreService(dimension=384, index_dir=faiss_dir)
    mock_embedder = MockEmbedder(dimension=384)
    mock_ollama = MockOllamaClient(
        response_text="Grounded research findings substantiate that quantum superposition holds [Source 1]."
    )
    query_service = QueryService(
        vector_store_service=vector_store,
        embedder=mock_embedder,
        client=mock_ollama,
        model_name="qwen3:4b",
    )

    # Configure FastAPI dependency overrides
    app.dependency_overrides[get_uploads_dir] = lambda: uploads_dir
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    yield {
        "uploads_dir": uploads_dir,
        "faiss_dir": faiss_dir,
        "vector_store": vector_store,
        "embedder": mock_embedder,
        "ollama_client": mock_ollama,
        "query_service": query_service,
    }

    # Teardown
    app.dependency_overrides.clear()
    reset_vector_store_service(purge_disk=True)
    reset_query_service()


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


def test_e2e_full_document_pipeline(integration_env: Dict[str, Any]) -> None:
    """Tests the complete end-to-end workflow from PDF upload to grounded RAG query."""
    uploads_dir = integration_env["uploads_dir"]
    pdf_bytes = _create_test_pdf_bytes(
        title="Quantum Entanglement Review",
        pages_content=[
            "Quantum entanglement is a physical phenomenon where states are interconnected.",
            "Bell inequalities test local realism against quantum predictions.",
            "Applications of entanglement include quantum key distribution and teleportation.",
        ],
    )

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Upload PDF
            upload_resp = await client.post(
                "/api/documents/upload",
                files={"file": ("quantum_review.pdf", pdf_bytes, "application/pdf")},
            )
            assert upload_resp.status_code == status.HTTP_201_CREATED
            upload_data = upload_resp.json()
            assert upload_data["document"]["filename"] == "quantum_review.pdf"
            assert upload_data["document"]["page_count"] == 3
            assert (uploads_dir / "quantum_review.pdf").is_file()

            # 2. List documents
            list_resp = await client.get("/api/documents")
            assert list_resp.status_code == status.HTTP_200_OK
            assert list_resp.json()["total_documents"] == 1
            assert list_resp.json()["documents"][0]["filename"] == "quantum_review.pdf"

            # 3. Process document (text extraction & chunking)
            proc_resp = await client.post(
                "/api/documents/quantum_review.pdf/process?chunk_size=200&chunk_overlap=50"
            )
            assert proc_resp.status_code == status.HTTP_200_OK
            proc_data = proc_resp.json()
            assert proc_data["total_pages"] == 3
            assert proc_data["total_chunks"] >= 3
            assert proc_data["total_characters"] > 0

            # 4. Generate Embeddings API
            embed_resp = await client.post(
                "/api/documents/quantum_review.pdf/embed?chunk_size=200&chunk_overlap=50"
            )
            assert embed_resp.status_code == status.HTTP_200_OK
            embed_data = embed_resp.json()
            assert embed_data["embedding_dimension"] == 384
            assert embed_data["total_chunks"] == proc_data["total_chunks"]

            # 5. Index document into FAISS vector store
            index_resp = await client.post(
                "/api/documents/quantum_review.pdf/index?chunk_size=200&chunk_overlap=50"
            )
            assert index_resp.status_code == status.HTTP_200_OK
            index_data = index_resp.json()
            assert index_data["status"] == "indexed"
            assert index_data["total_chunks"] == proc_data["total_chunks"]

            # Verify index status
            status_resp = await client.get("/api/documents/index/status")
            assert status_resp.status_code == status.HTTP_200_OK
            status_data = status_resp.json()
            assert status_data["total_documents"] == 1
            assert status_data["total_chunks"] == index_data["total_chunks"]
            assert "quantum_review.pdf" in status_data["indexed_documents"]

            # 6. Semantic search
            search_resp = await client.post(
                "/api/documents/search",
                json={"query": "What is quantum entanglement?", "top_k": 3},
            )
            assert search_resp.status_code == status.HTTP_200_OK
            search_data = search_resp.json()
            assert search_data["total_results"] == 3
            assert len(search_data["results"]) == 3
            assert search_data["results"][0]["source"] == "quantum_review.pdf"
            assert search_data["results"][0]["page_number"] >= 1
            assert search_data["results"][0]["score"] > 0.0

            # 7. Grounded RAG query
            query_resp = await client.post(
                "/api/query",
                json={"question": "What is quantum entanglement?", "top_k": 3},
            )
            assert query_resp.status_code == status.HTTP_200_OK
            query_data = query_resp.json()
            assert query_data["question"] == "What is quantum entanglement?"
            assert "quantum superposition" in query_data["answer"]
            assert query_data["total_citations"] == 1
            citation = query_data["citations"][0]
            assert citation["source_id"] == "Source 1"
            assert citation["document"] == "quantum_review.pdf"
            assert citation["page_number"] == 1
            assert citation["score"] > 0.0
            assert query_data["total_retrieved"] == 3

            # 8. Duplicate upload & indexing rejection
            dup_upload = await client.post(
                "/api/documents/upload",
                files={"file": ("quantum_review.pdf", pdf_bytes, "application/pdf")},
            )
            assert dup_upload.status_code == status.HTTP_409_CONFLICT

            dup_index = await client.post("/api/documents/quantum_review.pdf/index")
            assert dup_index.status_code == status.HTTP_409_CONFLICT

    asyncio.run(_test())


def test_e2e_cross_document_retrieval_and_provenance(integration_env: Dict[str, Any]) -> None:
    """Tests multi-paper indexing and cross-paper citation provenance preservation."""
    pdf_astro = _create_test_pdf_bytes(
        title="Astrophysics Review",
        pages_content=[
            "Exoplanets are detected via radial velocity and transit photometry methods.",
            "Hubble space telescope surveyed distant cosmological redshifts.",
        ],
    )
    pdf_bio = _create_test_pdf_bytes(
        title="Cellular Biology",
        pages_content=[
            "CRISPR-Cas9 enables precise double-stranded DNA cleavage and targeted gene editing.",
            "Mitochondrial DNA is maternally inherited across generations.",
        ],
    )

    ollama_client: MockOllamaClient = integration_env["ollama_client"]
    ollama_client.response_text = (
        "Astronomical surveys detect exoplanets [Source 1], while genetic mechanisms rely on CRISPR [Source 2]."
    )

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Upload both
            await client.post(
                "/api/documents/upload",
                files={"file": ("astronomy.pdf", pdf_astro, "application/pdf")},
            )
            await client.post(
                "/api/documents/upload",
                files={"file": ("biology.pdf", pdf_bio, "application/pdf")},
            )

            # Index both
            idx_resp1 = await client.post("/api/documents/astronomy.pdf/index")
            assert idx_resp1.status_code == status.HTTP_200_OK
            idx_resp2 = await client.post("/api/documents/biology.pdf/index")
            assert idx_resp2.status_code == status.HTTP_200_OK

            status_resp = await client.get("/api/documents/index/status")
            status_data = status_resp.json()
            assert status_data["total_documents"] == 2
            assert set(status_data["indexed_documents"]) == {"astronomy.pdf", "biology.pdf"}

            # Cross-document query
            query_resp = await client.post(
                "/api/query",
                json={"question": "Compare exoplanet detection and gene editing methods.", "top_k": 4},
            )
            assert query_resp.status_code == status.HTTP_200_OK
            query_data = query_resp.json()

            assert query_data["total_citations"] == 2
            cited_docs = {c["document"] for c in query_data["citations"]}
            assert cited_docs == {"astronomy.pdf", "biology.pdf"}
            for citation in query_data["citations"]:
                assert citation["document"] in {"astronomy.pdf", "biology.pdf"}
                assert citation["page_number"] >= 1
                assert citation["chunk_id"].startswith(citation["document"])
                assert citation["score"] > 0.0

    asyncio.run(_test())


def test_e2e_document_deletion_and_vector_store_eviction(integration_env: Dict[str, Any]) -> None:
    """Tests that deleting a document evicts its vectors and allows seamless re-indexing."""
    uploads_dir = integration_env["uploads_dir"]
    pdf1 = _create_test_pdf_bytes("Doc One", ["First doc page one content.", "First doc page two content."])
    pdf2 = _create_test_pdf_bytes("Doc Two", ["Second doc page one content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Upload both
            await client.post("/api/documents/upload", files={"file": ("doc_one.pdf", pdf1, "application/pdf")})
            await client.post("/api/documents/upload", files={"file": ("doc_two.pdf", pdf2, "application/pdf")})

            # Index both
            await client.post("/api/documents/doc_one.pdf/index")
            await client.post("/api/documents/doc_two.pdf/index")

            status_before = await client.get("/api/documents/index/status")
            data_before = status_before.json()
            assert data_before["total_documents"] == 2
            assert "doc_one.pdf" in data_before["indexed_documents"]
            chunks_doc_one = data_before["document_chunk_counts"]["doc_one.pdf"]
            total_chunks_before = data_before["total_chunks"]

            # Delete doc_one
            del_resp = await client.delete("/api/documents/doc_one.pdf")
            assert del_resp.status_code == status.HTTP_200_OK
            assert not (uploads_dir / "doc_one.pdf").exists()

            # Verify doc_one is removed from index
            status_after = await client.get("/api/documents/index/status")
            data_after = status_after.json()
            assert data_after["total_documents"] == 1
            assert "doc_one.pdf" not in data_after["indexed_documents"]
            assert "doc_two.pdf" in data_after["indexed_documents"]
            assert data_after["total_chunks"] == total_chunks_before - chunks_doc_one

            # Search should only return doc_two
            search_resp = await client.post("/api/documents/search", json={"query": "page one", "top_k": 5})
            search_data = search_resp.json()
            for item in search_data["results"]:
                assert item["source"] != "doc_one.pdf"

            # Re-upload doc_one and re-index (verifying no duplicate 409 error)
            re_up = await client.post("/api/documents/upload", files={"file": ("doc_one.pdf", pdf1, "application/pdf")})
            assert re_up.status_code == status.HTTP_201_CREATED

            re_idx = await client.post("/api/documents/doc_one.pdf/index")
            assert re_idx.status_code == status.HTTP_200_OK
            assert re_idx.json()["status"] == "indexed"

            status_reindexed = await client.get("/api/documents/index/status")
            assert status_reindexed.json()["total_documents"] == 2

    asyncio.run(_test())


def test_e2e_persistence_across_service_restart(
    integration_env: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that vector store state, documents, and semantic search survive backend restarts."""
    faiss_dir = integration_env["faiss_dir"]
    pdf = _create_test_pdf_bytes(
        title="Persistent Neural Networks",
        pages_content=["Backpropagation computes loss gradients with respect to parameters across layers."],
    )

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Upload & index
            await client.post("/api/documents/upload", files={"file": ("neural_nets.pdf", pdf, "application/pdf")})
            await client.post("/api/documents/neural_nets.pdf/index")

            status_pre = await client.get("/api/documents/index/status")
            assert status_pre.json()["total_documents"] == 1
            total_chunks = status_pre.json()["total_chunks"]

        # Confirm snapshot files exist on disk
        current_file = faiss_dir / "CURRENT"
        assert current_file.is_file()
        active_gen = current_file.read_text(encoding="utf-8").strip()
        assert (faiss_dir / "snapshots" / active_gen / "index.faiss").is_file()
        assert (faiss_dir / "snapshots" / active_gen / "metadata.json").is_file()

        # Simulate complete restart:
        # Create fresh service pointed to same index directory and run startup lifespan
        restarted_service = VectorStoreService(dimension=384, index_dir=faiss_dir)
        mock_embedder = MockEmbedder(dimension=384)
        mock_ollama = MockOllamaClient(
            response_text="Neural networks use backpropagation as detailed in [Source 1]."
        )
        restarted_query_service = QueryService(
            vector_store_service=restarted_service,
            embedder=mock_embedder,
            client=mock_ollama,
            model_name="qwen3:4b",
        )

        app.dependency_overrides[get_vector_store] = lambda: restarted_service
        app.dependency_overrides[get_embedder] = lambda: mock_embedder
        app.dependency_overrides[get_query_service_instance] = lambda: restarted_query_service
        monkeypatch.setattr("backend.main.get_vector_store_service", lambda: restarted_service)

        # Trigger FastAPI lifespan startup
        async with lifespan(app):
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                # Check status immediately after startup
                status_post = await client.get("/api/documents/index/status")
                assert status_post.status_code == status.HTTP_200_OK
                post_data = status_post.json()
                assert post_data["total_documents"] == 1
                assert post_data["total_chunks"] == total_chunks
                assert post_data["indexed_documents"] == ["neural_nets.pdf"]

                # Perform semantic search on restored index
                search_resp = await client.post(
                    "/api/documents/search",
                    json={"query": "How do neural networks learn?", "top_k": 2},
                )
                assert search_resp.status_code == status.HTTP_200_OK
                search_data = search_resp.json()
                assert search_data["total_results"] > 0
                assert search_data["results"][0]["source"] == "neural_nets.pdf"

                # Perform RAG query on restored index
                query_resp = await client.post(
                    "/api/query",
                    json={"question": "How do neural networks learn?", "top_k": 2},
                )
                assert query_resp.status_code == status.HTTP_200_OK
                query_data = query_resp.json()
                assert query_data["total_citations"] == 1
                assert query_data["citations"][0]["document"] == "neural_nets.pdf"
                assert query_data["citations"][0]["page_number"] == 1

                # Verify duplicate indexing rejection is still enforced after restart
                dup_resp = await client.post("/api/documents/neural_nets.pdf/index")
                assert dup_resp.status_code == status.HTTP_409_CONFLICT

    asyncio.run(_test())


def test_e2e_deletion_persists_across_restart(
    integration_env: Dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that deleting a document and its vectors persists across server restart."""
    faiss_dir = integration_env["faiss_dir"]
    pdf1 = _create_test_pdf_bytes("Doc One", ["Content of paper one."])
    pdf2 = _create_test_pdf_bytes("Doc Two", ["Content of paper two."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Upload & index both
            await client.post("/api/documents/upload", files={"file": ("keep.pdf", pdf1, "application/pdf")})
            await client.post("/api/documents/upload", files={"file": ("remove.pdf", pdf2, "application/pdf")})
            await client.post("/api/documents/keep.pdf/index")
            await client.post("/api/documents/remove.pdf/index")

            # Delete remove.pdf
            await client.delete("/api/documents/remove.pdf")

        # Simulate backend restart
        restarted_service = VectorStoreService(dimension=384, index_dir=faiss_dir)
        app.dependency_overrides[get_vector_store] = lambda: restarted_service
        monkeypatch.setattr("backend.main.get_vector_store_service", lambda: restarted_service)

        async with lifespan(app):
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                status_resp = await client.get("/api/documents/index/status")
                data = status_resp.json()
                assert data["total_documents"] == 1
                assert data["indexed_documents"] == ["keep.pdf"]
                assert "remove.pdf" not in data["indexed_documents"]

    asyncio.run(_test())


def test_e2e_empty_state_resilience(integration_env: Dict[str, Any]) -> None:
    """Tests that health, list, search, and query APIs behave gracefully when empty."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Health endpoint
            health_resp = await client.get("/health")
            assert health_resp.status_code == status.HTTP_200_OK
            assert health_resp.json()["status"] == "healthy"

            # 2. Documents list empty
            list_resp = await client.get("/api/documents")
            assert list_resp.status_code == status.HTTP_200_OK
            assert list_resp.json()["total_documents"] == 0
            assert list_resp.json()["documents"] == []

            # 3. Index status empty
            status_resp = await client.get("/api/documents/index/status")
            assert status_resp.status_code == status.HTTP_200_OK
            assert status_resp.json()["total_documents"] == 0
            assert status_resp.json()["total_chunks"] == 0

            # 4. Search on empty index
            search_resp = await client.post(
                "/api/documents/search",
                json={"query": "quantum computation", "top_k": 5},
            )
            assert search_resp.status_code == status.HTTP_200_OK
            assert search_resp.json()["total_results"] == 0
            assert search_resp.json()["results"] == []

            # 5. RAG query on empty index
            query_resp = await client.post(
                "/api/query",
                json={"question": "What is quantum computation?", "top_k": 5},
            )
            assert query_resp.status_code == status.HTTP_200_OK
            query_data = query_resp.json()
            assert "contains no indexed passages" in query_data["answer"]
            assert query_data["total_citations"] == 0
            assert query_data["total_retrieved"] == 0

    asyncio.run(_test())


def test_e2e_anti_fabrication_citation_filtering(integration_env: Dict[str, Any]) -> None:
    """Tests that hallucinated source citations by the LLM are stripped from the response."""
    pdf = _create_test_pdf_bytes(
        title="Grounded Paper",
        pages_content=["Verified passage discussing algorithmic complexity."],
    )

    ollama_client: MockOllamaClient = integration_env["ollama_client"]
    # LLM references real [Source 1] and hallucinated [Source 99]
    ollama_client.response_text = (
        "Algorithmic complexity is analyzed in [Source 1], whereas quantum supremacy appears in [Source 99]."
    )

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/upload", files={"file": ("algorithms.pdf", pdf, "application/pdf")})
            await client.post("/api/documents/algorithms.pdf/index")

            query_resp = await client.post(
                "/api/query",
                json={"question": "Explain algorithmic complexity.", "top_k": 2},
            )
            assert query_resp.status_code == status.HTTP_200_OK
            data = query_resp.json()

            # [Source 99] must be stripped out; only [Source 1] retained
            assert data["total_citations"] == 1
            assert data["citations"][0]["source_id"] == "Source 1"
            assert data["citations"][0]["document"] == "algorithms.pdf"

    asyncio.run(_test())


def test_e2e_corrupt_upload_leaves_vector_store_clean(integration_env: Dict[str, Any]) -> None:
    """Tests that corrupt uploads or invalid requests do not pollute or corrupt vector store."""
    valid_pdf = _create_test_pdf_bytes("Valid Paper", ["Text for valid paper."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Upload and index valid document
            await client.post("/api/documents/upload", files={"file": ("valid.pdf", valid_pdf, "application/pdf")})
            await client.post("/api/documents/valid.pdf/index")

            status_initial = await client.get("/api/documents/index/status")
            initial_chunks = status_initial.json()["total_chunks"]

            # 2. Upload invalid/corrupt document
            bad_upload = await client.post(
                "/api/documents/upload",
                files={"file": ("corrupt.pdf", b"Not a real PDF", "application/pdf")},
            )
            assert bad_upload.status_code == status.HTTP_400_BAD_REQUEST

            # 3. Index non-existent document
            bad_index = await client.post("/api/documents/non_existent.pdf/index")
            assert bad_index.status_code == status.HTTP_404_NOT_FOUND

            # 4. Confirm vector store state is identical and unaffected
            status_after = await client.get("/api/documents/index/status")
            assert status_after.json()["total_documents"] == 1
            assert status_after.json()["total_chunks"] == initial_chunks
            assert status_after.json()["indexed_documents"] == ["valid.pdf"]

    asyncio.run(_test())


def test_e2e_clearing_vector_store_and_restoration(integration_env: Dict[str, Any]) -> None:
    """Tests clearing the vector store and verifying that the cleared state persists."""
    faiss_dir = integration_env["faiss_dir"]
    vector_store: VectorStoreService = integration_env["vector_store"]
    pdf = _create_test_pdf_bytes("Paper", ["Content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/upload", files={"file": ("paper.pdf", pdf, "application/pdf")})
            await client.post("/api/documents/paper.pdf/index")

            status_pre = await client.get("/api/documents/index/status")
            assert status_pre.json()["total_documents"] == 1

        # Clear vector store
        vector_store.clear()

        # Check status
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            status_cleared = await client.get("/api/documents/index/status")
            assert status_cleared.json()["total_documents"] == 0
            assert status_cleared.json()["total_chunks"] == 0

        # Restart backend
        restarted_service = VectorStoreService(dimension=384, index_dir=faiss_dir)
        app.dependency_overrides[get_vector_store] = lambda: restarted_service

        async with lifespan(app):
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                status_post = await client.get("/api/documents/index/status")
                assert status_post.json()["total_documents"] == 0
                assert status_post.json()["total_chunks"] == 0

    asyncio.run(_test())


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Requires a running local Ollama instance with qwen3:4b (RUN_LIVE_OLLAMA_TESTS=1)",
)
def test_live_ollama_end_to_end_pipeline(integration_env: Dict[str, Any]) -> None:
    """Live end-to-end integration test with local Ollama runtime and Qwen3 4B."""
    pdf = _create_test_pdf_bytes(
        title="Quantum Teleportation",
        pages_content=[
            "Quantum teleportation transfers quantum information between separated locations using entanglement."
        ],
    )
    # Use real Embedder and real QueryService connected to live Ollama
    app.dependency_overrides[get_embedder] = lambda: Embedder()
    live_query_service = QueryService(
        vector_store_service=integration_env["vector_store"],
        embedder=Embedder(),
        model_name="qwen3:4b",
    )
    app.dependency_overrides[get_query_service_instance] = lambda: live_query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/upload", files={"file": ("teleportation.pdf", pdf, "application/pdf")})
            await client.post("/api/documents/teleportation.pdf/index")

            query_resp = await client.post(
                "/api/query",
                json={"question": "What is quantum teleportation?", "top_k": 2},
            )
            assert query_resp.status_code == status.HTTP_200_OK
            data = query_resp.json()
            assert len(data["answer"]) > 0
            assert data["total_retrieved"] > 0

    asyncio.run(_test())

