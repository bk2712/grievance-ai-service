"""Application configuration loaded from environment variables.

Uses pydantic-settings so every config value is typed, validated at
startup, and documented in one place.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Grievance AI service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Service identity ---
    app_name: str = "grievance-ai-service"
    app_env: Literal["dev", "staging", "prod", "test"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Networking ---
    host: str = "0.0.0.0"
    port: int = 8000

    # --- Auth ---
    # WHY: The Spring backend sends this via X-AI-Service-Token on every call.
    # Must match app.ai.api-token on the Spring side.
    ai_service_token: str = Field(
        default="change-me-in-production",
        description="Shared secret between Spring backend and AI service",
    )

    # --- Rate limiting ---
    # WHY: 60/min/token matches typical complaint-submission throughput while
    # still giving a safety ceiling against runaway callers.
    rate_limit_per_minute: int = 60

    # --- Redis cache ---
    redis_url: str = "redis://localhost:6379/0"
    # WHY: 24h is long enough that duplicate submissions (common when users
    # retry) hit the cache, but short enough that model upgrades propagate.
    cache_ttl_seconds: int = 60 * 60 * 24
    cache_enabled: bool = True

    # --- Model configuration ---
    # WHY: Pinning revisions keeps inference reproducible across machines
    # and prevents a surprise regression when HuggingFace mirrors update.
    blip_model_name: str = "Salesforce/blip-image-captioning-large"
    blip_model_revision: str = "main"

    flan_model_name: str = "google/flan-t5-large"
    flan_model_revision: str = "main"

    zero_shot_model_name: str = "facebook/bart-large-mnli"
    zero_shot_model_revision: str = "main"

    sentiment_model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"
    sentiment_model_revision: str = "main"

    # --- Image download ---
    # WHY: 10 MB is well above any phone photo; 10s timeout prevents a hung
    # upstream from occupying a worker indefinitely.
    image_download_max_bytes: int = 10 * 1024 * 1024
    image_download_timeout_seconds: float = 10.0

    # --- Inference tunables ---
    caption_max_new_tokens: int = 80
    summary_max_new_tokens: int = 160
    # WHY: BART-MNLI benefits from GPU but a CPU box is the common dev case;
    # -1 means CPU for the HF `pipeline()` API, 0 means first GPU.
    model_device: int = -1


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
