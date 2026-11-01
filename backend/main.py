"""FastAPI application for RAG-Based AI Research Assistant."""

from fastapi import FastAPI

# Initialize the FastAPI application
app = FastAPI(
    title="RAG-Based AI Research Assistant",
    description="A grounded academic research assistant powered by RAG and local LLM inference.",
    version="1.0.0",
)


@app.get("/health", tags=["Health"])
async def get_health() -> dict:
    """Health check endpoint to verify backend service status."""
    return {
        "status": "healthy",
        "application": "RAG-Based AI Research Assistant",
        "version": "1.0.0",
    }
