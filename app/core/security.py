"""Shared-secret auth for the Spring backend → AI service hop.

A single header, `X-AI-Service-Token`, must match AI_SERVICE_TOKEN from
config. Verified with `secrets.compare_digest` to prevent timing attacks.
"""
from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings

API_KEY_HEADER_NAME = "X-AI-Service-Token"

# WHY: APIKeyHeader(auto_error=False) advertises the scheme in the OpenAPI
# document but lets us return a custom 401 body rather than FastAPI's
# default "Not authenticated" string.
api_key_header = APIKeyHeader(name=API_KEY_HEADER_NAME, auto_error=False)


async def verify_service_token(
    x_ai_service_token: str | None = Header(default=None, alias=API_KEY_HEADER_NAME),
) -> str:
    """Validate the shared secret header; raise 401 on any failure.

    Returns the token on success so downstream dependencies (rate limiter)
    can key off it.
    """
    settings: Settings = get_settings()
    expected = settings.ai_service_token

    if not x_ai_service_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing {API_KEY_HEADER_NAME} header",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # WHY: compare_digest is constant-time; a plain `!=` would leak the
    # token prefix via timing differences across repeated attempts.
    if not secrets.compare_digest(x_ai_service_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid service token",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return x_ai_service_token
