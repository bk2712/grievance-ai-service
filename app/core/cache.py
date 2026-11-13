"""Async Redis cache helper with graceful fallback.

Grievances submitted by the same user often arrive multiple times
(retries, double-clicks). Caching the full analyze response for 24h
avoids re-running expensive BLIP + FLAN-T5 inference for the same input.

If Redis is unreachable we LOG and SKIP the cache rather than failing
the request — AI classification is a feature, not a critical path.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover - redis is a required dep in prod
    aioredis = None  # type: ignore[assignment]

from app.config import Settings

logger = logging.getLogger(__name__)


class CacheClient:
    """Thin async wrapper around redis.asyncio.Redis with safe fallback."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any | None = None
        self._available: bool = False

    async def connect(self) -> None:
        """Attempt to connect; on failure log once and run cache-less."""
        if not self._settings.cache_enabled:
            logger.info("cache_disabled_by_config")
            return
        if aioredis is None:
            logger.warning("cache_unavailable_redis_not_installed")
            return
        try:
            # WHY: decode_responses=True gives us str out, which lines up
            # with our JSON-based serialization.
            self._client = aioredis.from_url(
                self._settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            await self._client.ping()
            self._available = True
            logger.info("cache_connected", extra={"redis_url": self._settings.redis_url})
        except Exception as exc:  # noqa: BLE001 - we deliberately swallow all errors
            logger.warning(
                "cache_connect_failed_running_without_cache",
                extra={"error": repr(exc)},
            )
            self._available = False
            self._client = None

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception as exc:  # noqa: BLE001
                logger.warning("cache_close_failed", extra={"error": repr(exc)})
        self._client = None
        self._available = False

    @staticmethod
    def make_key(*parts: str | None) -> str:
        """Build a stable cache key from the significant request fields."""
        joined = "|".join(p or "" for p in parts)
        digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
        return f"grievance-ai:v1:{digest}"

    async def get(self, key: str) -> dict[str, Any] | None:
        if not self._available or self._client is None:
            return None
        try:
            raw = await self._client.get(key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_get_failed", extra={"error": repr(exc), "key": key})
            return None
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("cache_corrupt_entry", extra={"key": key})
            return None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        if not self._available or self._client is None:
            return
        try:
            await self._client.set(
                key,
                json.dumps(value, ensure_ascii=False),
                ex=self._settings.cache_ttl_seconds,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_set_failed", extra={"error": repr(exc), "key": key})

    @property
    def available(self) -> bool:
        return self._available
