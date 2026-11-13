"""BLIP image captioning model wrapper.

Loaded lazily at FastAPI startup (not at import time) so test modules
and tooling can import this file without materializing ~1.9GB of model
weights into memory.
"""
from __future__ import annotations

import io
import logging
import time
from typing import Any

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

logger = logging.getLogger(__name__)


class VisionCaptioner:
    """Lazy, thread-safe-ish wrapper around Salesforce/blip-image-captioning-large."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        max_new_tokens: int = 80,
        device: int = -1,
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._max_new_tokens = max_new_tokens
        # WHY: HuggingFace pipelines use -1=CPU / 0=first GPU. We mirror
        # that convention here so callers can set a single env var.
        self._device = torch.device("cuda" if device >= 0 and torch.cuda.is_available() else "cpu")
        self._processor: BlipProcessor | None = None
        self._model: BlipForConditionalGeneration | None = None

    def load(self) -> None:
        """Materialize weights. Call from FastAPI lifespan at startup."""
        if self._model is not None:
            return
        logger.info(
            "loading_model",
            extra={"model": self._model_name, "revision": self._revision, "device": str(self._device)},
        )
        t0 = time.perf_counter()
        self._processor = BlipProcessor.from_pretrained(
            self._model_name, revision=self._revision
        )
        self._model = BlipForConditionalGeneration.from_pretrained(
            self._model_name, revision=self._revision
        ).to(self._device)
        self._model.eval()
        logger.info(
            "model_loaded",
            extra={"model": self._model_name, "load_seconds": round(time.perf_counter() - t0, 2)},
        )

    def generate_caption_from_bytes(self, image_bytes: bytes) -> str:
        """Return a short natural-language caption for the given image bytes.

        This is a synchronous CPU/GPU-bound call. The route handler wraps
        it in asyncio.to_thread so the event loop stays responsive.
        """
        if self._model is None or self._processor is None:
            raise RuntimeError("VisionCaptioner.load() was not called before use")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs: Any = self._processor(image, return_tensors="pt").to(self._device)

        with torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=self._max_new_tokens)

        caption: str = self._processor.decode(output[0], skip_special_tokens=True)
        return caption.strip()

    def generate_caption(self, image_path: str) -> str:
        """Convenience wrapper that reads from a filesystem path."""
        with open(image_path, "rb") as fh:
            return self.generate_caption_from_bytes(fh.read())
