"""Voice Activity Detection (VAD) and wake-word parsing utilities."""

from __future__ import annotations

import re

import numpy as np


class EnergyVAD:
    """Real-time RMS energy Voice Activity Detector for float32/int16 PCM chunks."""

    def __init__(self, energy_threshold: float = 0.015) -> None:
        if energy_threshold <= 0:
            raise ValueError("energy_threshold must be positive.")
        self.energy_threshold = energy_threshold

    @staticmethod
    def compute_rms(samples: np.ndarray) -> float:
        """Compute root-mean-square energy normalized to [-1.0, 1.0]."""
        if samples.size == 0:
            return 0.0
        arr = samples.astype(np.float32)
        if np.issubdtype(samples.dtype, np.integer):
            arr = arr / 32768.0
        return float(np.sqrt(np.mean(np.square(arr))))

    def is_speech(self, samples: np.ndarray) -> bool:
        """Return True if the audio chunk exceeds the speech energy threshold."""
        return self.compute_rms(samples) >= self.energy_threshold


def detect_wake_word(transcript: str, wake_word: str = "friday") -> tuple[bool, str]:
    """Check whether transcript addresses the wake word and extract the trailing command."""
    text = transcript.strip()
    if not text:
        return False, ""

    escaped = re.escape(wake_word.strip())
    pattern = re.compile(rf"^(?:hey\s+|ok\s+|hi\s+)?{escaped}[\s,!.:;?-]*(.*)$", re.IGNORECASE)
    match = pattern.match(text)
    if match:
        return True, match.group(1).strip()

    # Also match wake word anywhere as a standalone word (e.g. "Good morning, FRIDAY")
    word_pattern = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
    if word_pattern.search(text):
        return True, text

    return False, ""
