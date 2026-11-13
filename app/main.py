"""FastAPI application factory and lifespan.

Models load inside the lifespan context manager so startup logs make
sense ("loading BLIP..." / "loading FLAN-T5..." / "ready") and so a
graceful shutdown closes the Redis connection and the httpx client.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.config import Settings, get_settings
from app.core.cache import CacheClient
from app.core.logging import configure_logging, set_request_id
from app.routes.analyze import _rate_limit_key, router as analyze_router
from app.routes.health import router as health_router
from app.schemas.analyze import ProblemDetail
from app.services.classifier import ClassifierService
from models.department_classifier import DepartmentClassifier
from models.report_generator import ReportGenerator
from models.sentiment_classifier import SentimentClassifier
from models.vision_caption import VisionCaptioner

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Lifespan — model loading + cache connection
# ----------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = get_settings()
    configure_logging(settings.log_level)

    logger.info(
        "service_starting",
        extra={"app_name": settings.app_name, "app_env": settings.app_env},
    )
    app.state.ready = False

    # --- Instantiate model wrappers (lightweight — no weights yet) ---
    vision = VisionCaptioner(
        model_name=settings.blip_model_name,
        revision=settings.blip_model_revision,
        max_new_tokens=settings.caption_max_new_tokens,
        device=settings.model_device,
    )
    report = ReportGenerator(
        model_name=settings.flan_model_name,
        revision=settings.flan_model_revision,
        max_new_tokens=settings.summary_max_new_tokens,
        device=settings.model_device,
    )
    department = DepartmentClassifier(
        model_name=settings.zero_shot_model_name,
        revision=settings.zero_shot_model_revision,
        device=settings.model_device,
    )
    sentiment = SentimentClassifier(
        model_name=settings.sentiment_model_name,
        revision=settings.sentiment_model_revision,
        device=settings.model_device,
    )

    # --- Load weights sequentially so logs are easy to read ---
    t0 = time.perf_counter()
    vision.load()
    report.load()
    department.load()
    sentiment.load()
    logger.info(
        "all_models_loaded",
        extra={"total_load_seconds": round(time.perf_counter() - t0, 2)},
    )

    # --- Cache (best-effort) ---
    cache = CacheClient(settings)
    await cache.connect()
    app.state.cache = cache

    # --- Classifier service wires everything together ---
    classifier = ClassifierService(
        settings=settings,
        vision=vision,
        report=report,
        department=department,
        sentiment=sentiment,
    )
    app.state.classifier = classifier
    app.state.ready = True
    logger.info("service_ready")

    try:
        yield
    finally:
        logger.info("service_shutting_down")
        app.state.ready = False
        try:
            await classifier.aclose()
        except Exception as exc:  # noqa: BLE001
            logger.warning("classifier_close_failed", extra={"error": repr(exc)})
        try:
            await cache.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_close_failed", extra={"error": repr(exc)})
        logger.info("service_stopped")


# ----------------------------------------------------------------------
# Application factory
# ----------------------------------------------------------------------
def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Grievance AI Service",
        description=(
            "Classifies citizen grievances into department, priority, "
            "sentiment, and a human-readable summary. Called server-to-"
            "server by the Spring backend using the X-AI-Service-Token "
            "shared secret."
        ),
        version="1.0.0",
        lifespan=lifespan,
        openapi_tags=[
            {"name": "analyze", "description": "Grievance classification"},
            {"name": "health", "description": "Liveness and readiness probes"},
        ],
    )

    # --- Request ID + access log middleware ---
    @app.middleware("http")
    async def _request_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get("X-Request-ID")
        rid = set_request_id(incoming or uuid.uuid4().hex)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_unhandled_exception",
                extra={"method": request.method, "path": request.url.path},
            )
            raise
        duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        response.headers["X-Request-ID"] = rid
        return response

    # --- Rate limiter (slowapi) ---
    limiter = Limiter(
        key_func=_rate_limit_key,
        default_limits=[f"{settings.rate_limit_per_minute}/minute"],
    )
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        from app.core.logging import get_request_id
        problem = ProblemDetail(
            title="Too Many Requests",
            status=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: {exc.detail}",
            instance=str(request.url),
            request_id=get_request_id(),
        )
        return JSONResponse(
            problem.model_dump(exclude_none=True),
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": "60"},
        )

    # --- Validation / HTTP / unhandled error handlers (RFC 7807-ish) ---
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        from app.core.logging import get_request_id
        problem = ProblemDetail(
            title="Unprocessable Entity",
            status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Request body failed validation",
            instance=str(request.url),
            request_id=get_request_id(),
        )
        body = problem.model_dump(exclude_none=True)
        body["errors"] = exc.errors()
        return JSONResponse(body, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)

    @app.exception_handler(Exception)
    async def _unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        from app.core.logging import get_request_id
        logger.exception(
            "unhandled_exception",
            extra={"method": request.method, "path": request.url.path},
        )
        problem = ProblemDetail(
            title="Internal Server Error",
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred",
            instance=str(request.url),
            request_id=get_request_id(),
        )
        return JSONResponse(
            problem.model_dump(exclude_none=True),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    # --- Routes ---
    # WHY: SlowAPIMiddleware pairs with app.state.limiter to apply the
    # Limiter's default_limits to every route automatically. Health and
    # metrics endpoints are read-only probes with no auth, so being
    # covered by the same ceiling is acceptable (and the 60 req/min
    # default is well above kube's typical probe cadence of 1/10s).
    from slowapi.middleware import SlowAPIMiddleware
    app.add_middleware(SlowAPIMiddleware)

    app.include_router(health_router)
    app.include_router(analyze_router)

    # --- Prometheus /metrics ---
    Instrumentator(
        excluded_handlers=["/metrics", "/healthz", "/readyz"],
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

    # --- OpenAPI security scheme ---
    _attach_security_scheme(app)

    return app


def _attach_security_scheme(app: FastAPI) -> None:
    """Advertise the X-AI-Service-Token header in the OpenAPI doc."""
    from fastapi.openapi.utils import get_openapi

    def custom_openapi() -> dict:  # type: ignore[type-arg]
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        schema.setdefault("components", {}).setdefault("securitySchemes", {})[
            "ServiceToken"
        ] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-AI-Service-Token",
        }
        # WHY: Apply the scheme globally so Swagger UI shows the "Authorize"
        # button once rather than per-endpoint.
        schema["security"] = [{"ServiceToken": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[assignment]


app = create_app()
