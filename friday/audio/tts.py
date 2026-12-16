"""Text-to-Speech (TTS) backends with natural phrasing, device selection, and instant interruption."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import threading
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


def sanitize_speech_text(text: str) -> str:
    """Clean markdown, code syntax, and symbols so TTS sounds natural and conversational."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    # Strip fenced code blocks down to a short spoken note
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", cleaned)
    # Remove markdown links [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # Remove bare URLs
    cleaned = re.sub(r"https?://\S+", "web link", cleaned)
    # Strip markdown headings, bold/italic markers, inline backticks, bullets
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("`", "").replace("**", "").replace("__", "")
    cleaned = cleaned.replace("->", " to ").replace("=>", " leads to ")
    # Collapse excessive whitespace/newlines into natural pauses
    cleaned = re.sub(r"\n+", ". ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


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


class UnifiedWindowsTTS(TTSBackend):
    """Natural Edge-TTS (with offline Windows SAPI5 fallback) played via sounddevice for instant barge-in."""

    EDGE_VOICES: tuple[dict[str, str], ...] = (
        {"id": "edge:en-US-AriaNeural", "name": "FRIDAY Neural (Aria - US English)"},
        {"id": "edge:en-GB-SoniaNeural", "name": "FRIDAY Neural (Sonia - UK English)"},
        {"id": "edge:en-US-GuyNeural", "name": "Neural (Guy - US English)"},
    )

    def __init__(
        self,
        rate: int = 185,
        voice_id: str | None = None,
        volume: float = 0.95,
        output_device_index: int | None = None,
    ) -> None:
        self._rate = max(80, min(int(rate), 350))
        self._voice_id = voice_id or "edge:en-US-AriaNeural"
        self._volume = max(0.0, min(float(volume), 1.0))
        self._output_device_index = output_device_index
        self._speaking = threading.Event()
        self._interrupt = threading.Event()
        self._play_lock = threading.Lock()
        self._generation = 0
        self._thread: threading.Thread | None = None

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def set_rate(self, words_per_minute: int) -> None:
        self._rate = max(80, min(int(words_per_minute), 350))

    def set_voice(self, voice_id: str) -> None:
        self._voice_id = voice_id.strip() or "edge:en-US-AriaNeural"

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(float(volume), 1.0))

    def set_output_device(self, device_index: int | None) -> None:
        self._output_device_index = device_index

    def list_voices(self) -> list[dict[str, str]]:
        """List available neural Edge voices and offline Windows SAPI voices."""
        voices = list(self.EDGE_VOICES)
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            try:
                sp = win32com.client.Dispatch("SAPI.SpVoice")
                for token in sp.GetVoices():
                    voices.append(
                        {
                            "id": f"sapi:{token.Id}",
                            "name": f"Offline SAPI: {token.GetDescription()}",
                        }
                    )
            finally:
                pythoncom.CoUninitialize()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not enumerate SAPI voices: %s", exc)
        return voices

    def stop(self) -> None:
        """Abort active playback immediately (<50ms)."""
        self._generation += 1
        self._interrupt.set()
        self._speaking.clear()

    def _edge_rate_string(self) -> str:
        pct = int(round(((self._rate - 185) / 185.0) * 100.0))
        pct = max(-45, min(pct, 80))
        return f"+{pct}%" if pct >= 0 else f"{pct}%"

    def _synthesize_edge(self, text: str, voice_name: str) -> tuple[np.ndarray, int]:
        import edge_tts
        import imageio_ffmpeg

        rate_str = self._edge_rate_string()

        async def _fetch() -> bytes:
            comm = edge_tts.Communicate(text, voice=voice_name, rate=rate_str)
            buf = bytearray()
            async for chunk in comm.stream():
                if self._interrupt.is_set():
                    break
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        mp3_bytes = asyncio.run(_fetch())
        if not mp3_bytes or self._interrupt.is_set():
            return np.zeros(0, dtype=np.float32), 24000

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                "24000",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.decode('utf-8', 'ignore')[:160]}")
        return np.frombuffer(proc.stdout, dtype=np.float32).copy(), 24000

    def _synthesize_sapi(self, text: str, sapi_token_id: str | None = None) -> tuple[np.ndarray, int]:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            # Map WPM [80..350] to SAPI Rate [-6..+6]
            sapi_rate = max(-6, min(6, int(round((self._rate - 185) / 25.0))))
            voice.Rate = sapi_rate
            if sapi_token_id:
                for token in voice.GetVoices():
                    if str(token.Id) == sapi_token_id:
                        voice.Voice = token
                        break
            stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
            stream.Format.Type = 22  # SAFT22kHz16BitMono
            voice.AudioOutputStream = stream
            voice.Speak(text, 0)
            raw = bytes(stream.GetData())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, 22050
        finally:
            pythoncom.CoUninitialize()

    def _play_pcm(self, samples: np.ndarray, sample_rate: int, gen_id: int) -> None:
        if samples.size == 0 or self._interrupt.is_set() or gen_id != self._generation:
            return
        import sounddevice as sd

        scaled = np.clip(samples * self._volume, -1.0, 1.0).astype(np.float32, copy=False)
        block = int(sample_rate * 0.04)  # 40ms chunks -> sub-40ms interruption response

        with self._play_lock:
            if self._interrupt.is_set() or gen_id != self._generation:
                return
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=self._output_device_index,
            ) as out:
                for idx in range(0, len(scaled), block):
                    if self._interrupt.is_set() or gen_id != self._generation:
                        break
                    chunk = scaled[idx : idx + block].reshape(-1, 1)
                    out.write(chunk)

    def _run_utterance(self, raw_text: str, gen_id: int) -> None:
        clean = sanitize_speech_text(raw_text)
        if not clean:
            return
        self._speaking.set()
        try:
            if gen_id != self._generation or self._interrupt.is_set():
                return
            if self._voice_id.startswith("sapi:"):
                pcm, sr = self._synthesize_sapi(clean, self._voice_id[len("sapi:") :])
            else:
                edge_name = self._voice_id[len("edge:") :] if self._voice_id.startswith("edge:") else self._voice_id
                try:
                    pcm, sr = self._synthesize_edge(clean, edge_name)
                except Exception as exc:  # noqa: BLE001
                    logger.info("Edge TTS unavailable (%s); using offline Windows SAPI5.", exc)
                    pcm, sr = self._synthesize_sapi(clean)

            self._play_pcm(pcm, sr, gen_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TTS playback error: %s", exc)
        finally:
            if gen_id == self._generation:
                self._speaking.clear()

    def speak(self, text: str, blocking: bool = False) -> None:
        clean = sanitize_speech_text(text)
        if not clean:
            return
        self.stop()
        self._interrupt.clear()
        gen_id = self._generation
        if blocking:
            self._run_utterance(clean, gen_id)
            return
        self._thread = threading.Thread(
            target=self._run_utterance,
            args=(clean, gen_id),
            daemon=True,
        )
        self._thread.start()


class Pyttsx3TTS(UnifiedWindowsTTS):
    """Backwards-compatible alias providing reliable Windows SAPI5 + Edge TTS."""

    def __init__(self, rate: int = 185, voice_id: str | None = None) -> None:
        super().__init__(rate=rate, voice_id=voice_id or "sapi:")
