"""POST /api/v1/analyze — the single public endpoint of this service."""
from __future__ import annotations

import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from slowapi.util import get_remote_address

from app.core.cache import CacheClient
from app.core.security import verify_service_token
from app.deps import get_cache, get_classifier
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from app.services.classifier import ClassifierService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["analyze"])


def _rate_limit_key(request: Request) -> str:
    """Prefer the service token as the rate-limit bucket; fall back to IP.

    WHY: Every legit caller sends the same shared secret, so the token
    IS the identity we care about. Falling back to IP keeps anonymous
    probing bounded. get_remote_address can return None under some
    ASGI transports (notably httpx ASGITransport in tests), so we
    coerce to a stable string.
    """
    token = request.headers.get("X-AI-Service-Token")
    if token:
        return f"token:{token[:16]}"  # prefix only, never log full token
    remote = get_remote_address(request) or "unknown"
    return f"ip:{remote}"


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify a grievance (department, priority, sentiment, summary)",
    response_description="Classification result",
    dependencies=[Depends(verify_service_token)],
)
async def analyze_grievance(
    request: Request,
    payload: AnalyzeRequest,
    classifier: Annotated[ClassifierService, Depends(get_classifier)],
    cache: Annotated[CacheClient | None, Depends(get_cache)],
) -> AnalyzeResponse:
    """Run the four-model pipeline against a grievance and return the result."""
    # Rate limiting is attached to the route in main.py via slowapi.
    t_start = time.perf_counter()

    cache_key: str | None = None
    if cache is not None and cache.available:
        cache_key = CacheClient.make_key(
            payload.title,
            payload.description,
            str(payload.image_url) if payload.image_url else None,
        )
        cached = await cache.get(cache_key)
        if cached is not None:
            logger.info(
                "analyze_cache_hit",
                extra={"grievance_id": payload.grievance_id, "cache_key": cache_key},
            )
            return AnalyzeResponse.model_validate(cached)

    response = await classifier.analyze(payload)

    if cache_key is not None and cache is not None:
        await cache.set(cache_key, response.model_dump(by_alias=True, mode="json"))

    logger.info(
        "analyze_completed",
        extra={
            "grievance_id": payload.grievance_id,
            "department": response.suggested_department.value,
            "priority": response.suggested_priority.value,
            "sentiment": response.sentiment.value,
            "confidence": response.confidence,
            "duration_ms": int((time.perf_counter() - t_start) * 1000),
            "had_image": payload.image_url is not None,
        },
    )
    return response


__all__ = ["router", "_rate_limit_key"]
