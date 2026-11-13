"""Classifier service — orchestrates vision + text + sentiment + department.

This is the only place that stitches the four models together. Keeping
it isolated makes it the natural dependency-injection boundary for
tests: unit tests mock `ClassifierService.analyze` directly instead of
having to stub each model.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from app.config import Settings
from app.schemas.analyze import (
    AnalyzeRequest,
    AnalyzeResponse,
    Department,
    Priority,
    Sentiment,
)
from models.department_classifier import DepartmentClassifier
from models.report_generator import ReportGenerator
from models.sentiment_classifier import SentimentClassifier
from models.vision_caption import VisionCaptioner

logger = logging.getLogger(__name__)

# WHY: These keyword lists are intentionally short and government-domain
# specific. They cover the standard "escalate" vocabulary that users
# reach for when they're genuinely distressed. The sentiment model
# already covers general anger — these catch the orthogonal URGENCY axis
# that sentiment alone misses ("gas leak" can be stated calmly).
_CRITICAL_KEYWORDS: tuple[str, ...] = (
    "fire", "gas leak", "collapsed", "collapsing", "electrocuted",
    "electrocution", "dying", "died", "death", "fatal", "unconscious",
    "bleeding", "emergency", "live wire", "exposed wire",
)
_HIGH_KEYWORDS: tuple[str, ...] = (
    "urgent", "immediately", "danger", "dangerous", "sewage", "overflow",
    "contaminated", "no water", "no power", "blackout", "outbreak",
    "hospital", "injured", "accident", "flood", "flooding", "unsafe",
    "children", "elderly", "pregnant",
)


class ImageFetchError(RuntimeError):
    """Raised when an upstream image cannot be fetched/decoded safely."""


class ClassifierService:
    """Owns the four model instances and the end-to-end analyze pipeline."""

    def __init__(
        self,
        settings: Settings,
        vision: VisionCaptioner,
        report: ReportGenerator,
        department: DepartmentClassifier,
        sentiment: SentimentClassifier,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._vision = vision
        self._report = report
        self._department = department
        self._sentiment = sentiment
        self._http = http_client or httpx.AsyncClient(
            timeout=settings.image_download_timeout_seconds,
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------
    # Image fetching
    # ------------------------------------------------------------------
    async def _download_image(self, url: str) -> bytes:
        """Fetch image bytes with size/timeout guards.

        Raises ImageFetchError on any failure — the caller treats this
        as "proceed without image" rather than failing the whole request.
        """
        try:
            async with self._http.stream("GET", url) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "")
                if not content_type.startswith("image/"):
                    raise ImageFetchError(
                        f"Non-image content-type: {content_type!r}"
                    )
                chunks: list[bytes] = []
                total = 0
                max_bytes = self._settings.image_download_max_bytes
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise ImageFetchError(
                            f"Image exceeds {max_bytes} bytes"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as exc:
            raise ImageFetchError(f"HTTP error fetching image: {exc!r}") from exc

    # ------------------------------------------------------------------
    # Priority heuristic
    # ------------------------------------------------------------------
    @staticmethod
    def _infer_priority(
        combined_text: str,
        sentiment: Sentiment,
        sentiment_confidence: float,
    ) -> Priority:
        """Combine keyword scan + sentiment to produce a priority bucket."""
        lower = combined_text.lower()

        for kw in _CRITICAL_KEYWORDS:
            if kw in lower:
                return Priority.CRITICAL

        high_hits = sum(1 for kw in _HIGH_KEYWORDS if kw in lower)

        # WHY: Strongly-confident negative sentiment is a strong signal
        # that the citizen is distressed; bump priority a notch.
        strong_negative = sentiment is Sentiment.NEGATIVE and sentiment_confidence >= 0.90

        if high_hits >= 2 or (high_hits >= 1 and strong_negative):
            return Priority.HIGH
        if high_hits >= 1 or strong_negative:
            return Priority.MEDIUM
        if sentiment is Sentiment.NEGATIVE:
            return Priority.MEDIUM
        return Priority.LOW

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    async def analyze(self, request: AnalyzeRequest) -> AnalyzeResponse:
        """Run the full vision+text pipeline and return a classification."""
        image_caption: str | None = None

        if request.image_url is not None:
            try:
                image_bytes = await self._download_image(str(request.image_url))
                # WHY: BLIP's forward pass is CPU/GPU-bound and blocks for
                # ~1-5s. asyncio.to_thread hands it to the default executor
                # so the event loop keeps accepting new requests.
                image_caption = await asyncio.to_thread(
                    self._vision.generate_caption_from_bytes, image_bytes
                )
                logger.info(
                    "image_captioned",
                    extra={
                        "caption_chars": len(image_caption),
                        "image_bytes": len(image_bytes),
                    },
                )
            except ImageFetchError as exc:
                logger.warning(
                    "image_fetch_failed_continuing_without",
                    extra={"error": str(exc), "image_url": str(request.image_url)},
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "image_caption_failed_continuing_without",
                    extra={"error": repr(exc)},
                )

        combined_text = _build_combined_text(
            title=request.title,
            description=request.description,
            image_caption=image_caption,
        )

        # Fan out the two classifiers in parallel — they're independent.
        department_task = asyncio.to_thread(self._department.classify, combined_text)
        sentiment_task = asyncio.to_thread(self._sentiment.classify, combined_text)
        summary_task = asyncio.to_thread(
            self._report.generate_summary,
            request.title,
            request.description,
            image_caption,
        )

        (
            (dept_label, dept_conf),
            (sent_label, sent_conf),
            summary,
        ) = await asyncio.gather(department_task, sentiment_task, summary_task)

        sentiment_enum = Sentiment(sent_label)
        priority = self._infer_priority(combined_text, sentiment_enum, sent_conf)

        # WHY: Overall confidence is the arithmetic mean of the two
        # classification confidences. Summary quality isn't a probability,
        # so we don't fold it in. Priority is heuristic — likewise excluded.
        overall_conf = round((dept_conf + sent_conf) / 2.0, 4)

        return AnalyzeResponse(
            suggestedDepartment=Department(dept_label),
            suggestedPriority=priority,
            sentiment=sentiment_enum,
            summary=summary,
            confidence=overall_conf,
        )


def _build_combined_text(
    title: str, description: str, image_caption: str | None
) -> str:
    """Concatenate the three text sources the classifiers see."""
    parts = [f"Title: {title}", f"Description: {description}"]
    if image_caption:
        parts.append(f"Image: {image_caption}")
    return "\n".join(parts)
