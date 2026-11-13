"""End-to-end tests for POST /api/v1/analyze (mocked models)."""
from __future__ import annotations

import pytest
from httpx import AsyncClient

VALID_BODY = {
    "grievanceId": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
    "title": "Overflowing sewage",
    "description": "The manhole has been overflowing for 3 days near the school.",
    "imageUrl": None,
}


@pytest.mark.asyncio
async def test_healthz(client: AsyncClient) -> None:
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_readyz_ready(client: AsyncClient) -> None:
    resp = await client.get("/readyz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["models_loaded"] is True


@pytest.mark.asyncio
async def test_analyze_requires_auth(client: AsyncClient) -> None:
    resp = await client.post("/api/v1/analyze", json=VALID_BODY)
    assert resp.status_code == 401
    assert "Missing" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_analyze_rejects_bad_token(client: AsyncClient) -> None:
    resp = await client.post(
        "/api/v1/analyze",
        json=VALID_BODY,
        headers={"X-AI-Service-Token": "wrong"},
    )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid service token"


@pytest.mark.asyncio
async def test_analyze_happy_path(client: AsyncClient, ai_token: str) -> None:
    resp = await client.post(
        "/api/v1/analyze",
        json=VALID_BODY,
        headers={"X-AI-Service-Token": ai_token},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body.keys()) == {
        "suggestedDepartment",
        "suggestedPriority",
        "sentiment",
        "summary",
        "confidence",
    }
    assert body["suggestedDepartment"] == "SANITATION"
    assert body["suggestedPriority"] == "HIGH"
    assert body["sentiment"] == "NEGATIVE"
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["summary"], str) and body["summary"]


@pytest.mark.asyncio
async def test_analyze_invalid_body_returns_422(
    client: AsyncClient, ai_token: str
) -> None:
    resp = await client.post(
        "/api/v1/analyze",
        json={"grievanceId": "g1"},  # missing title + description
        headers={"X-AI-Service-Token": ai_token},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["title"] == "Unprocessable Entity"
    assert isinstance(body["errors"], list)


@pytest.mark.asyncio
async def test_analyze_rejects_extra_fields(
    client: AsyncClient, ai_token: str
) -> None:
    bad = dict(VALID_BODY, unexpected="field")
    resp = await client.post(
        "/api/v1/analyze",
        json=bad,
        headers={"X-AI-Service-Token": ai_token},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_analyze_empty_title_422(
    client: AsyncClient, ai_token: str
) -> None:
    bad = dict(VALID_BODY, title="")
    resp = await client.post(
        "/api/v1/analyze",
        json=bad,
        headers={"X-AI-Service-Token": ai_token},
    )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_analyze_calls_classifier_once(
    client: AsyncClient, ai_token: str, fake_classifier
) -> None:
    fake_classifier.analyze.reset_mock()
    resp = await client.post(
        "/api/v1/analyze",
        json=VALID_BODY,
        headers={"X-AI-Service-Token": ai_token},
    )
    assert resp.status_code == 200
    assert fake_classifier.analyze.await_count == 1


@pytest.mark.asyncio
async def test_metrics_endpoint_exposed(client: AsyncClient) -> None:
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert "python_info" in resp.text or "process_" in resp.text
