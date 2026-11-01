"""Tests for FastAPI health check API endpoint."""

import asyncio
from httpx import ASGITransport, AsyncClient

from backend.main import app


def test_health_endpoint() -> None:
    """Test that GET /health returns HTTP 200 and expected status fields."""

    async def _test() -> None:
        # Use in-memory ASGITransport to avoid local socket network binding
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/health")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert data["application"] == "RAG-Based AI Research Assistant"
            assert data["version"] == "1.0.0"

    asyncio.run(_test())

