"""Tests for MCP auto-generation from OpenAPI."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from amortized.main import app


@pytest.mark.asyncio
async def test_mcp_endpoint_mounted() -> None:
    """The /mcp endpoint is mounted and reachable (406 = needs SSE negotiation)."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/mcp")
    assert response.status_code != 404


@pytest.mark.asyncio
async def test_mcp_does_not_break_health() -> None:
    with patch("amortized.db.check_db_health", new_callable=AsyncMock, return_value=True):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_morty_creates_jobs_only_through_confirmation_cards() -> None:
    """Morty validates (the UI renders a card) and the user's Confirm creates the job, so Studio
    tracks every job Morty starts. A retry goes through validate_retry_job's card the same way."""
    from fastapi import FastAPI

    from amortized.api.jobs import router as jobs_router
    from amortized.mcp.server import create_mcp_server

    jobs_app = FastAPI()
    jobs_app.include_router(jobs_router)
    names = {tool.name for tool in create_mcp_server(jobs_app).tools}
    assert {"validate_eval_job", "validate_retry_job"} <= names
    assert not names & {"create_sdg_job", "create_training_job", "create_eval_job", "retry_job"}
