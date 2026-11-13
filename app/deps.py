"""FastAPI dependency providers.

Models, cache, and the classifier service are instantiated once at
startup (in `app.main.lifespan`) and stashed on `app.state`. These
functions pull them off state so route handlers can `Depends(...)` on
them cleanly and tests can override them.
"""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status

from app.core.cache import CacheClient
from app.services.classifier import ClassifierService


def get_classifier(request: Request) -> ClassifierService:
    classifier: ClassifierService | None = getattr(request.app.state, "classifier", None)
    if classifier is None:
        # WHY: /readyz is responsible for keeping traffic off a half-loaded
        # service; if we land here anyway, 503 is the correct signal.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classifier not initialised",
        )
    return classifier


def get_cache(request: Request) -> CacheClient | None:
    return getattr(request.app.state, "cache", None)


__all__ = ["get_classifier", "get_cache", "Depends"]
