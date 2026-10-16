"""Unit tests for the Embedder module."""

import numpy as np
import pytest

from src.chunker import TextChunk
from src.embedder import Embedder


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Fixture providing a cached Embedder instance for tests."""
    return Embedder()


def test_embedder_dimension_and_shape(embedder: Embedder):
    """Test that embedding dimension is 384 and output shapes are 2D float32 arrays."""
    assert embedder.dimension == 384

    chunks = [
        TextChunk(
            text="First chunk of research text on neural networks.",
            source="paper1.pdf",
            page_number=1,
            chunk_id="paper1.pdf_p1_c0",
        ),
        TextChunk(
            text="Second chunk detailing experimental benchmarks.",
            source="paper1.pdf",
            page_number=2,
            chunk_id="paper1.pdf_p2_c0",
        ),
    ]

    chunk_embeddings = embedder.embed_chunks(chunks)
    assert isinstance(chunk_embeddings, np.ndarray)
    assert chunk_embeddings.shape == (2, 384)
    assert chunk_embeddings.dtype == np.float32

    query_embedding = embedder.embed_query("neural networks evaluation")
    assert isinstance(query_embedding, np.ndarray)
    assert query_embedding.shape == (1, 384)
    assert query_embedding.dtype == np.float32


def test_embeddings_are_normalized(embedder: Embedder):
    """Test that generated embeddings are unit L2-normalized."""
    emb = embedder.embed_query("verification of unit vector length")
    norm = float(np.linalg.norm(emb[0]))
    assert np.isclose(norm, 1.0, atol=1e-5)


def test_embedder_accepts_strings_and_chunks(embedder: Embedder):
    """Test that embed_chunks seamlessly accepts TextChunk objects and plain strings."""
    mixed_input = [
        "Plain text string about artificial intelligence.",
        TextChunk(
            text="Text chunk about vector similarity search.",
            source="doc.pdf",
            page_number=1,
            chunk_id="doc.pdf_p1_c0",
        ),
    ]

    embeddings = embedder.embed_chunks(mixed_input)
    assert embeddings.shape == (2, 384)


def test_embedder_semantic_similarity_ranking(embedder: Embedder):
    """Test that semantically relevant text has a significantly higher similarity score."""
    query = "How does Retrieval-Augmented Generation improve language models?"

    relevant_text = "Retrieval-Augmented Generation provides external factual context to reduce hallucinations in LLMs."
    irrelevant_text = "Baking sourdough bread requires flour, water, salt, and a healthy starter culture."

    q_vec = embedder.embed_query(query)
    doc_vecs = embedder.embed_chunks([relevant_text, irrelevant_text])

    # Inner product of normalized vectors equals cosine similarity
    sim_relevant = float(np.dot(q_vec[0], doc_vecs[0]))
    sim_irrelevant = float(np.dot(q_vec[0], doc_vecs[1]))

    assert sim_relevant > sim_irrelevant
    assert sim_relevant > 0.40
    assert (sim_relevant - sim_irrelevant) > 0.30


def test_embedder_empty_inputs(embedder: Embedder):
    """Test handling of empty sequences and empty queries."""
    empty_res = embedder.embed_chunks([])
    assert isinstance(empty_res, np.ndarray)
    assert empty_res.shape == (0, 384)
    assert empty_res.dtype == np.float32

    with pytest.raises(ValueError) as exc_query:
        embedder.embed_query("")
    assert "cannot be empty" in str(exc_query.value)

    with pytest.raises(ValueError) as exc_whitespace:
        embedder.embed_query("    \t\n   ")
    assert "cannot be empty" in str(exc_whitespace.value)


def test_embedder_invalid_inputs(embedder: Embedder):
    """Test error handling for non-string queries and invalid chunk elements."""
    with pytest.raises(TypeError):
        embedder.embed_query(12345)  # type: ignore

    with pytest.raises(TypeError):
        embedder.embed_chunks("not a sequence of chunks, but a single string")  # type: ignore

    with pytest.raises(ValueError) as exc_empty_chunk:
        embedder.embed_chunks(["Valid chunk", "   "])
    assert "contains empty or whitespace-only text" in str(exc_empty_chunk.value)


def test_embedder_model_caching():
    """Test that multiple Embedder instances share the cached underlying model."""
    embedder_1 = Embedder()
    embedder_2 = Embedder()
    assert embedder_1._model is embedder_2._model
