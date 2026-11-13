"""Unit tests for ClassifierService — models are fully mocked."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.config import get_settings
from app.schemas.analyze import AnalyzeRequest, Priority, Sentiment
from app.services.classifier import ClassifierService


def _make_service() -> tuple[ClassifierService, dict[str, MagicMock]]:
    vision = MagicMock()
    vision.generate_caption_from_bytes = MagicMock(return_value="a flooded road")

    report = MagicMock()
    report.generate_summary = MagicMock(return_value="A short summary.")

    department = MagicMock()
    department.classify = MagicMock(return_value=("SANITATION", 0.82))

    sentiment = MagicMock()
    sentiment.classify = MagicMock(return_value=("NEGATIVE", 0.95))

    svc = ClassifierService(
        settings=get_settings(),
        vision=vision,
        report=report,
        department=department,
        sentiment=sentiment,
    )
    return svc, {
        "vision": vision,
        "report": report,
        "department": department,
        "sentiment": sentiment,
    }


@pytest.mark.asyncio
async def test_analyze_no_image_skips_vision() -> None:
    svc, mocks = _make_service()
    try:
        req = AnalyzeRequest(
            grievanceId="g-1",
            title="Garbage not collected",
            description="The garbage has not been collected for a week.",
            imageUrl=None,
        )
        resp = await svc.analyze(req)
    finally:
        await svc.aclose()

    mocks["vision"].generate_caption_from_bytes.assert_not_called()
    mocks["department"].classify.assert_called_once()
    mocks["sentiment"].classify.assert_called_once()
    mocks["report"].generate_summary.assert_called_once()

    assert resp.suggested_department.value == "SANITATION"
    assert resp.sentiment is Sentiment.NEGATIVE
    assert 0.0 <= resp.confidence <= 1.0


def test_priority_critical_keyword_wins() -> None:
    svc, _ = _make_service()
    priority = svc._infer_priority(
        "There is a gas leak on main street",
        Sentiment.NEUTRAL,
        0.60,
    )
    assert priority is Priority.CRITICAL


def test_priority_high_two_keywords() -> None:
    svc, _ = _make_service()
    priority = svc._infer_priority(
        "Flooding has made it dangerous for children walking to school",
        Sentiment.NEGATIVE,
        0.70,
    )
    assert priority is Priority.HIGH


def test_priority_high_single_keyword_plus_strong_negative() -> None:
    svc, _ = _make_service()
    priority = svc._infer_priority(
        "Sewage everywhere, please help.",
        Sentiment.NEGATIVE,
        0.95,
    )
    assert priority is Priority.HIGH


def test_priority_medium_default_negative() -> None:
    svc, _ = _make_service()
    priority = svc._infer_priority(
        "The streetlight bulb is broken.",
        Sentiment.NEGATIVE,
        0.70,
    )
    assert priority is Priority.MEDIUM


def test_priority_low_positive() -> None:
    svc, _ = _make_service()
    priority = svc._infer_priority(
        "Thanks for fixing the road.",
        Sentiment.POSITIVE,
        0.95,
    )
    assert priority is Priority.LOW
