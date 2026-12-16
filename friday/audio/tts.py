"""Text-to-Speech (TTS) backends with speed configuration and interruption support."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class TTSBackend(ABC):
    """Abstract interface for spoken output with interruption support."""

    @abstractmethod
    def speak(self, text: str, blocking: bool = False) -> None:
        """Speak text aloud."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately interrupt active speech output."""

    @abstractmethod
    def is_speaking(self) -> bool:
        """Return True while speech is currently playing."""

    @abstractmethod
    def set_rate(self, words_per_minute: int) -> None:
        """Configure speech speed."""

    @abstractmethod
    def set_voice(self, voice_id: str) -> None:
        """Select a configured voice identifier."""


class Pyttsx3TTS(TTSBackend):
    """Offline, interruptible Windows SAPI5 TTS backend powered by pyttsx3."""

    def __init__(self, rate: int = 185, voice_id: str | None = None) -> None:
        self._rate = rate
        self._voice_id = voice_id
        self._lock = threading.Lock()
        self._speaking = threading.Event()
        self._interrupt = threading.Event()
        self._active_engine = None
        self._thread: threading.Thread | None = None

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def set_rate(self, words_per_minute: int) -> None:
        self._rate = max(80, min(int(words_per_minute), 350))

    def set_voice(self, voice_id: str) -> None:
        self._voice_id = voice_id

    def list_voices(self) -> list[dict[str, str]]:
        """List locally installed OS voices."""
        try:
            import pyttsx3

            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []
            return [{"id": str(v.id), "name": str(v.name)} for v in voices]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not enumerate pyttsx3 voices: %s", exc)
            return []

    def stop(self) -> None:
        """Interrupt any currently playing speech."""
        self._interrupt.set()
        with self._lock:
            if self._active_engine is not None:
                try:
                    self._active_engine.stop()
                except Exception:  # noqa: BLE001
                    pass
        self._speaking.clear()

    def _run_utterance(self, text: str) -> None:
        self._interrupt.clear()
        self._speaking.set()
        try:
            import pyttsx3

            engine = pyttsx3.init()
            with self._lock:
                self._active_engine = engine
            engine.setProperty("rate", self._rate)
            if self._voice_id:
                engine.setProperty("voice", self._voice_id)

            # Speak sentence-by-sentence so interruption reacts quickly between clauses.
            chunks = [c.strip() for c in text.replace("\n", ". ").split(". ") if c.strip()]
            for chunk in chunks:
                if self._interrupt.is_set():
                    break
                engine.say(chunk)
                engine.runAndWait()
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS playback error: %s", exc)
        finally:
            with self._lock:
                self._active_engine = None
            self._speaking.clear()

    def speak(self, text: str, blocking: bool = False) -> None:
        clean = text.strip()
        if not clean:
            return
        self.stop()
        if blocking:
            self._run_utterance(clean)
            return
        self._thread = threading.Thread(target=self._run_utterance, args=(clean,), daemon=True)
        self._thread.start()
