"""Binary sentiment classifier (SST-2 DistilBERT) with NEUTRAL bucketing."""
from __future__ import annotations

import logging
import time
from typing import Any

from transformers import pipeline

logger = logging.getLogger(__name__)

# WHY: SST-2 is a binary model (POSITIVE / NEGATIVE). Grievances are
# overwhelmingly negative, but a confidence band near 0.5 is better
# represented as NEUTRAL than as a weak POSITIVE/NEGATIVE guess.
_NEUTRAL_LOWER = 0.60
_NEUTRAL_UPPER = 0.60  # i.e. any score < 0.60 for the top class → NEUTRAL


class SentimentClassifier:
    """Lazy wrapper around DistilBERT SST-2."""

    def __init__(self, model_name: str, revision: str, device: int = -1) -> None:
        self._model_name = model_name
        self._revision = revision
        self._device = device
        self._pipe: Any | None = None

    def load(self) -> None:
        if self._pipe is not None:
            return
        logger.info(
            "loading_model",
            extra={"model": self._model_name, "revision": self._revision},
        )
        t0 = time.perf_counter()
        self._pipe = pipeline(
            "sentiment-analysis",
            model=self._model_name,
            revision=self._revision,
            device=self._device,
            truncation=True,
        )
        logger.info(
            "model_loaded",
            extra={"model": self._model_name, "load_seconds": round(time.perf_counter() - t0, 2)},
        )

    def classify(self, text: str) -> tuple[str, float]:
        """Return (sentiment, confidence) with sentiment in POSITIVE/NEUTRAL/NEGATIVE."""
        if self._pipe is None:
            raise RuntimeError("SentimentClassifier.load() was not called before use")

        result = self._pipe(text[:512])[0]  # SST-2 was trained on short inputs
        raw_label: str = result["label"].upper()
        confidence: float = float(result["score"])

        if confidence < _NEUTRAL_LOWER:
            return "NEUTRAL", confidence
        if raw_label == "POSITIVE":
            return "POSITIVE", confidence
        return "NEGATIVE", confidence
