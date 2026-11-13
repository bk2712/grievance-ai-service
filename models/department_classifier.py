"""Zero-shot department classifier using facebook/bart-large-mnli.

The 10 department labels are the ones the Spring backend knows about;
keep this list in sync with the Department enum on the Java side.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from transformers import pipeline

logger = logging.getLogger(__name__)

# WHY: These must match the Department enum used by the Spring backend.
# Changing them silently would mean the backend receives values it
# cannot route — so we hardcode and comment rather than config-driving.
DEPARTMENT_LABELS: tuple[str, ...] = (
    "REVENUE",
    "HEALTH",
    "EDUCATION",
    "PUBLIC_WORKS",
    "POLICE",
    "TRANSPORT",
    "WATER",
    "SANITATION",
    "ELECTRICITY",
    "OTHER",
)

# WHY: BART-MNLI classifies against *natural-language* hypotheses, not
# bare slugs. These descriptions produce much better zero-shot accuracy
# than feeding it "SANITATION", "WATER", etc. directly. We map the
# natural label back to the enum value after inference.
_LABEL_DESCRIPTIONS: dict[str, str] = {
    "REVENUE": "tax, revenue, land records, or property registration issue",
    "HEALTH": "public health, hospital, clinic, or disease outbreak issue",
    "EDUCATION": "school, teacher, student, or education department issue",
    "PUBLIC_WORKS": "road, bridge, pothole, construction, or public infrastructure issue",
    "POLICE": "crime, safety, law enforcement, or police misconduct issue",
    "TRANSPORT": "bus, auto, transport authority, or vehicle regulation issue",
    "WATER": "drinking water, water supply, pipeline leak, or water quality issue",
    "SANITATION": "garbage, sewage, drainage, or sanitation issue",
    "ELECTRICITY": "power outage, electrical pole, voltage, or electricity billing issue",
    "OTHER": "a complaint that does not fit the other listed categories",
}


class DepartmentClassifier:
    """Lazy wrapper around a zero-shot-classification pipeline."""

    def __init__(self, model_name: str, revision: str, device: int = -1) -> None:
        self._model_name = model_name
        self._revision = revision
        self._device = device
        self._pipe: Any | None = None
        self._hypotheses: list[str] = [_LABEL_DESCRIPTIONS[d] for d in DEPARTMENT_LABELS]
        self._hypothesis_to_label: dict[str, str] = {
            _LABEL_DESCRIPTIONS[d]: d for d in DEPARTMENT_LABELS
        }

    def load(self) -> None:
        if self._pipe is not None:
            return
        logger.info(
            "loading_model",
            extra={"model": self._model_name, "revision": self._revision},
        )
        t0 = time.perf_counter()
        self._pipe = pipeline(
            "zero-shot-classification",
            model=self._model_name,
            revision=self._revision,
            device=self._device,
        )
        logger.info(
            "model_loaded",
            extra={"model": self._model_name, "load_seconds": round(time.perf_counter() - t0, 2)},
        )

    def classify(self, text: str) -> tuple[str, float]:
        """Return (department_enum_value, confidence_0_to_1)."""
        if self._pipe is None:
            raise RuntimeError("DepartmentClassifier.load() was not called before use")

        result = self._pipe(
            text,
            candidate_labels=self._hypotheses,
            # WHY: multi_label=False because every grievance has one owning
            # department; multi_label=True would skew probabilities low.
            multi_label=False,
        )
        top_hypothesis = result["labels"][0]
        confidence = float(result["scores"][0])
        label = self._hypothesis_to_label.get(top_hypothesis, "OTHER")
        return label, confidence
