"""Shared pytest fixtures ensuring tests never mutate real user data directories."""

from pathlib import Path
import pytest

import backend.services.vector_store as vs_module


@pytest.fixture(autouse=True, scope="session")
def isolate_default_index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Redirects DEFAULT_INDEX_DIR to an isolated temporary directory for the test session."""
    test_index_dir = tmp_path_factory.mktemp("faiss_index_session")
    vs_module.DEFAULT_INDEX_DIR = test_index_dir
    return test_index_dir

