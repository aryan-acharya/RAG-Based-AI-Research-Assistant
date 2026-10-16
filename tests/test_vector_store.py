"""Unit tests for the FAISS vector store module."""

import numpy as np
import pytest

from src.chunker import TextChunk
from src.embedder import Embedder
from src.vector_store import FAISSVectorStore, SearchResult


@pytest.fixture
def sample_chunks() -> list[TextChunk]:
    """Fixture providing three sample TextChunk instances with distinct metadata."""
    return [
        TextChunk(
            text="Passage about quantum computing algorithms.",
            source="quantum.pdf",
            page_number=3,
            chunk_id="quantum.pdf_p3_c0",
        ),
        TextChunk(
            text="Passage describing deep learning backpropagation.",
            source="deep_learning.pdf",
            page_number=12,
            chunk_id="deep_learning.pdf_p12_c1",
        ),
        TextChunk(
            text="Passage covering optical telescope astronomy.",
            source="astronomy.pdf",
            page_number=45,
            chunk_id="astronomy.pdf_p45_c2",
        ),
    ]


def test_vector_store_add_and_retrieve_deterministic(sample_chunks: list[TextChunk]):
    """Test indexing and retrieving with deterministic unit vectors."""
    store = FAISSVectorStore(dimension=3)
    assert store.total_chunks == 0

    # Three orthogonal unit vectors
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],  # matches query [1, 0, 0]
            [0.0, 1.0, 0.0],  # matches query [0, 1, 0]
            [0.0, 0.0, 1.0],  # matches query [0, 0, 1]
        ],
        dtype=np.float32,
    )

    store.add_chunks(sample_chunks, embeddings)
    assert store.total_chunks == 3

    # Query targeting first vector
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    results = store.search(query_vec, top_k=1)

    assert len(results) == 1
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk.chunk_id == "quantum.pdf_p3_c0"
    assert np.isclose(results[0].score, 1.0, atol=1e-5)


def test_vector_store_ranking_order(sample_chunks: list[TextChunk]):
    """Test that search results are strictly returned in descending order of similarity score."""
    store = FAISSVectorStore(dimension=2)

    # 3 vectors with decreasing alignment to query [1, 0]
    # Vec 0: angle 0 deg (cos = 1.0)
    # Vec 1: angle 45 deg (cos ~ 0.707)
    # Vec 2: angle 90 deg (cos = 0.0)
    embeddings = np.array(
        [
            [1.0, 0.0],
            [float(np.cos(np.pi / 4)), float(np.sin(np.pi / 4))],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    store.add_chunks(sample_chunks, embeddings)

    query_vec = np.array([[1.0, 0.0]], dtype=np.float32)
    results = store.search(query_vec, top_k=3)

    assert len(results) == 3
    assert results[0].chunk.chunk_id == sample_chunks[0].chunk_id
    assert results[1].chunk.chunk_id == sample_chunks[1].chunk_id
    assert results[2].chunk.chunk_id == sample_chunks[2].chunk_id

    # Verify descending scores
    assert results[0].score >= results[1].score >= results[2].score
    assert np.isclose(results[0].score, 1.0, atol=1e-4)
    assert np.isclose(results[1].score, np.cos(np.pi / 4), atol=1e-4)
    assert np.isclose(results[2].score, 0.0, atol=1e-4)


def test_metadata_preservation(sample_chunks: list[TextChunk]):
    """Test that all original metadata (source filename, page number, chunk ID) is fully preserved."""
    store = FAISSVectorStore(dimension=3)
    embeddings = np.eye(3, dtype=np.float32)
    store.add_chunks(sample_chunks, embeddings)

    query_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    results = store.search(query_vec, top_k=1)

    top_chunk = results[0].chunk
    assert top_chunk.source == "deep_learning.pdf"
    assert top_chunk.page_number == 12
    assert top_chunk.chunk_id == "deep_learning.pdf_p12_c1"
    assert "deep learning backpropagation" in top_chunk.text

    # Verify dictionary serialization
    result_dict = results[0].to_dict()
    assert "chunk" in result_dict
    assert "score" in result_dict
    assert result_dict["chunk"]["source"] == "deep_learning.pdf"
    assert result_dict["chunk"]["page_number"] == 12


def test_empty_index_behavior():
    """Test that searching an unpopulated index safely returns an empty list."""
    store = FAISSVectorStore(dimension=4)
    query_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    results = store.search(query_vec, top_k=5)
    assert results == []

    # Adding empty chunks is a clean no-op
    store.add_chunks([], np.empty((0, 4), dtype=np.float32))
    assert store.total_chunks == 0


def test_invalid_top_k():
    """Test validation errors for invalid top_k parameter."""
    store = FAISSVectorStore(dimension=3)
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError):
        store.search(query_vec, top_k=0)

    with pytest.raises(ValueError):
        store.search(query_vec, top_k=-3)

    with pytest.raises(TypeError):
        store.search(query_vec, top_k="5")  # type: ignore


def test_top_k_larger_than_total_chunks(sample_chunks: list[TextChunk]):
    """Test that requesting top_k greater than indexed chunk count returns all available chunks without errors."""
    store = FAISSVectorStore(dimension=3)
    store.add_chunks(sample_chunks[:2], np.eye(3, dtype=np.float32)[:2])

    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # 2 chunks available, asking for 10
    results = store.search(query_vec, top_k=10)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == sample_chunks[0].chunk_id


def test_dimension_and_shape_mismatches(sample_chunks: list[TextChunk]):
    """Test dimension validation during addition and search."""
    store = FAISSVectorStore(dimension=3)

    # Dimension mismatch in embeddings: 4D into 3D store
    wrong_dim_embeddings = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(ValueError) as exc_dim:
        store.add_chunks(sample_chunks, wrong_dim_embeddings)
    assert "Embedding dimension" in str(exc_dim.value)

    # Count mismatch: 3 chunks but 2 embeddings
    wrong_count_embeddings = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError) as exc_count:
        store.add_chunks(sample_chunks, wrong_count_embeddings)
    assert "does not match embedding count" in str(exc_count.value)

    # 1D embeddings passed to add_chunks
    with pytest.raises(ValueError) as exc_1d:
        store.add_chunks(sample_chunks, np.zeros((3,), dtype=np.float32))
    assert "must be 2-dimensional" in str(exc_1d.value)

    # Query with wrong dimension
    with pytest.raises(ValueError) as exc_query:
        store.search(np.array([1.0, 0.0], dtype=np.float32))
    assert "query_embedding must have shape" in str(exc_query.value)


def test_clear_index(sample_chunks: list[TextChunk]):
    """Test that clear() resets vectors and chunk records."""
    store = FAISSVectorStore(dimension=3)
    store.add_chunks(sample_chunks, np.eye(3, dtype=np.float32))
    assert store.total_chunks == 3

    store.clear()
    assert store.total_chunks == 0
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert store.search(query_vec) == []


def test_end_to_end_embedder_and_vector_store_integration():
    """Integration test connecting the real Embedder with FAISSVectorStore."""
    embedder = Embedder()
    store = FAISSVectorStore(dimension=embedder.dimension)

    chunks = [
        TextChunk(
            text="FAISS is a library for dense vector similarity search developed by Meta.",
            source="faiss_manual.pdf",
            page_number=1,
            chunk_id="faiss_manual.pdf_p1_c0",
        ),
        TextChunk(
            text="Photosynthesis is the process by which green plants synthesize nutrients from sunlight.",
            source="biology.pdf",
            page_number=10,
            chunk_id="biology.pdf_p10_c0",
        ),
    ]

    embeddings = embedder.embed_chunks(chunks)
    store.add_chunks(chunks, embeddings)

    query = "How do vector databases perform fast similarity search?"
    q_vec = embedder.embed_query(query)

    results = store.search(q_vec, top_k=2)

    assert len(results) == 2
    # The FAISS chunk must be ranked #1
    assert results[0].chunk.source == "faiss_manual.pdf"
    assert results[0].chunk.page_number == 1
    assert results[0].score > results[1].score
