"""Voice Activity Detection (VAD) and wake-word parsing utilities."""

from __future__ import annotations

import re

import numpy as np


class EnergyVAD:
    """Real-time RMS energy Voice Activity Detector with optional adaptive noise floor."""

    def __init__(self, energy_threshold: float = 0.015) -> None:
        if energy_threshold <= 0:
            raise ValueError("energy_threshold must be positive.")
        self.energy_threshold = float(energy_threshold)
        self.noise_floor: float = 0.0

    @staticmethod
    def compute_rms(samples: np.ndarray) -> float:
        """Compute root-mean-square energy normalized to [-1.0, 1.0]."""
        if samples.size == 0:
            return 0.0
        arr = samples.astype(np.float32)
        if np.issubdtype(samples.dtype, np.integer):
            arr = arr / 32768.0
        return float(np.sqrt(np.mean(np.square(arr))))

    def calibrate_noise_floor(self, ambient_samples: np.ndarray, multiplier: float = 2.5) -> float:
        """Estimate ambient noise floor and adjust threshold safely upward if room is noisy."""
        rms = self.compute_rms(ambient_samples)
        self.noise_floor = rms
        adaptive = max(self.energy_threshold, min(rms * multiplier, 0.12))
        self.energy_threshold = adaptive
        return self.energy_threshold

    def is_speech(self, samples: np.ndarray, threshold_override: float | None = None) -> bool:
        """Return True if the audio chunk exceeds the speech energy threshold."""
        threshold = self.energy_threshold if threshold_override is None else threshold_override
        return self.compute_rms(samples) >= threshold


def detect_wake_word(transcript: str, wake_word: str = "friday") -> tuple[bool, str]:
    """Check whether transcript addresses the wake word and extract the trailing command."""
    text = transcript.strip()
    if not text:
        return False, ""

    escaped = re.escape(wake_word.strip())
    pattern = re.compile(
        rf"^(?:(?:hey|ok|okay|hi)[\s,]+)?{escaped}[\s,!.:;?-]*(.*)$",
        re.IGNORECASE,
    )
    match = pattern.match(text)
    if match:
        return True, match.group(1).strip()

    # Also match wake word anywhere as a standalone word (e.g. "Good morning, FRIDAY")
    word_pattern = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
    if word_pattern.search(text):
        return True, text

    return False, ""
