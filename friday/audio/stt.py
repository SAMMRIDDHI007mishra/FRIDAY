"""Local Speech-to-Text (STT) backend using faster-whisper."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


class STTBackend(ABC):
    """Abstract Speech-to-Text interface."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a mono PCM audio array into text."""


class FasterWhisperSTT(STTBackend):
    """Local Whisper inference using faster-whisper (lazy-loaded on first use)."""

    def __init__(
        self,
        model_size: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            logger.info("Loading faster-whisper model '%s' on %s...", self.model_size, self.device)
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        if audio.size == 0:
            return ""
        arr = audio.astype(np.float32)
        if np.issubdtype(audio.dtype, np.integer):
            arr = arr / 32768.0
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)

        model = self._ensure_model()
        segments, _info = model.transcribe(arr, beam_size=1, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
