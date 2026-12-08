"""FastAPI application for RAG-Based AI Research Assistant."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys
from typing import AsyncGenerator, List

# Cap BLAS/OpenMP thread pools before importing numpy/torch/faiss to keep RAM low
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Ensure repository root is on sys.path so backend and src packages can be imported
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import documents, query
from backend.services.vector_store import get_vector_store_service

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

logger = logging.getLogger(__name__)


def get_allowed_cors_origins() -> List[str]:
    """Parses CORS allowed origins from CORS_ALLOWED_ORIGINS or uses safe local defaults."""
    raw = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    # Never combine wildcard '*' with allow_credentials=True
    return [origin for origin in origins if origin != "*"] or ["http://localhost:3000"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application lifecycle: restores vector store index on startup."""
    service = get_vector_store_service()
    if service.has_persisted_index():
        try:
            logger.info("Persisted index found. Restoring vector store from disk...")
            service.load_from_disk()
            logger.info(
                "Restored vector store: %d documents, %d chunks.",
                service.total_documents,
                service.total_chunks,
            )
        except Exception as exc:
            logger.critical("Failed to restore vector store index on startup: %s", exc)
            raise RuntimeError(f"Vector store startup restoration failed: {exc}") from exc
    else:
        logger.info("No persisted vector store index found at startup.")
    yield


# Initialize the FastAPI application
app = FastAPI(
    title="RAG-Based AI Research Assistant",
    description="A grounded academic research assistant powered by RAG and local LLM inference.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for configured frontend origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Register routers
app.include_router(documents.router)
app.include_router(query.router)


@app.get("/health", tags=["Health"])
async def get_health() -> dict:
    """Health check endpoint to verify backend service status."""
    return {
        "status": "healthy",
        "application": "RAG-Based AI Research Assistant",
        "version": "1.0.0",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
