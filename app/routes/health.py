"""Health and readiness probes.

/healthz   — liveness: always 200 if the process is up.
/readyz    — readiness: 200 only once every model has finished loading
             AND the lifespan has flagged readiness.
"""
from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", summary="Liveness probe", status_code=status.HTTP_200_OK)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", summary="Readiness probe")
async def readyz(request: Request) -> JSONResponse:
    ready: bool = bool(getattr(request.app.state, "ready", False))
    cache_available = False
    cache = getattr(request.app.state, "cache", None)
    if cache is not None:
        cache_available = bool(getattr(cache, "available", False))

    body = {
        "status": "ready" if ready else "starting",
        "models_loaded": ready,
        "cache_available": cache_available,
    }
    code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(body, status_code=code)
