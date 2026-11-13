"""Shared pytest fixtures.

These fixtures stand up the FastAPI app WITHOUT loading real model
weights by stubbing the model classes and the lifespan's cache/http
side effects. Any individual test can further override the classifier
service via `app.dependency_overrides[get_classifier]`.
"""
from __future__ import annotations

import os
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

# WHY: Settings reads env vars at import time via get_settings(); force
# a known token BEFORE any app module gets imported so compare_digest
# in the auth middleware behaves predictably across the test session.
os.environ.setdefault("AI_SERVICE_TOKEN", "test-token-123")
os.environ.setdefault("CACHE_ENABLED", "false")
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("LOG_LEVEL", "WARNING")


@pytest.fixture(scope="session")
def ai_token() -> str:
    return os.environ["AI_SERVICE_TOKEN"]


@pytest.fixture
def fake_classifier() -> MagicMock:
    """Return a MagicMock ClassifierService with a configurable analyze()."""
    from app.schemas.analyze import (
        AnalyzeResponse,
        Department,
        Priority,
        Sentiment,
    )

    mock = MagicMock()
    mock.aclose = AsyncMock(return_value=None)

    async def _fake_analyze(payload: Any) -> AnalyzeResponse:
        return AnalyzeResponse(
            suggestedDepartment=Department.SANITATION,
            suggestedPriority=Priority.HIGH,
            sentiment=Sentiment.NEGATIVE,
            summary="Mocked summary for test.",
            confidence=0.9,
        )

    mock.analyze = AsyncMock(side_effect=_fake_analyze)
    return mock


@pytest_asyncio.fixture
async def app_with_fake_models(fake_classifier: MagicMock) -> AsyncIterator[Any]:
    """Create a FastAPI app whose lifespan is short-circuited past model loading."""
    # Import here so env vars are set first.
    from app.core.cache import CacheClient
    from app.main import create_app
    from app import deps

    app = create_app()

    # WHY: Skip the real lifespan — it would download ~5 GB of weights
    # and connect to Redis. We populate app.state directly as the lifespan
    # would, using mocks.
    app.state.ready = True
    app.state.classifier = fake_classifier
    cache = CacheClient.__new__(CacheClient)
    cache._settings = None  # type: ignore[attr-defined]
    cache._client = None  # type: ignore[attr-defined]
    cache._available = False  # type: ignore[attr-defined]
    app.state.cache = cache

    # Override deps to return our fakes rather than reading app.state
    # (dependency_overrides is cleaner than monkey-patching).
    app.dependency_overrides[deps.get_classifier] = lambda: fake_classifier
    app.dependency_overrides[deps.get_cache] = lambda: cache

    yield app

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(app_with_fake_models: Any) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app_with_fake_models)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
