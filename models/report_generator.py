"""FLAN-T5 summary generator.

Lazy-loaded at FastAPI startup so importing this module doesn't trigger
a multi-GB download.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from transformers import pipeline

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Wraps a HuggingFace text2text pipeline (google/flan-t5-large)."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        max_new_tokens: int = 160,
        device: int = -1,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._max_new_tokens = max_new_tokens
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
            "text2text-generation",
            model=self._model_name,
            revision=self._revision,
            device=self._device,
        )
        logger.info(
            "model_loaded",
            extra={"model": self._model_name, "load_seconds": round(time.perf_counter() - t0, 2)},
        )

    def generate_summary(
        self,
        title: str,
        description: str,
        image_caption: str | None = None,
    ) -> str:
        """Produce a 1-2 sentence neutral summary of the grievance."""
        if self._pipe is None:
            raise RuntimeError("ReportGenerator.load() was not called before use")

        image_clause = f'\nImage shows: "{image_caption}"' if image_caption else ""
        prompt = (
            "You are a government grievance intake assistant. Summarize the "
            "following citizen complaint in 1 to 2 short, neutral sentences. "
            "Do not invent facts.\n\n"
            f'Title: "{title}"\n'
            f'Description: "{description}"'
            f"{image_clause}\n\n"
            "Summary:"
        )

        output = self._pipe(
            prompt,
            max_new_tokens=self._max_new_tokens,
            do_sample=False,
            # WHY: no_repeat_ngram_size tames FLAN-T5's tendency to echo
            # phrases from the prompt verbatim.
            no_repeat_ngram_size=3,
        )
        return output[0]["generated_text"].strip()

    def generate_detailed_report(self, caption: str) -> str:
        """Legacy entry point retained for backward compatibility."""
        if self._pipe is None:
            raise RuntimeError("ReportGenerator.load() was not called before use")
        prompt = (
            "You are a government inspection reporting system. Based on the "
            f'image description "{caption}", write a short factual report.'
        )
        output = self._pipe(prompt, max_new_tokens=self._max_new_tokens, do_sample=False)
        return output[0]["generated_text"].strip()
