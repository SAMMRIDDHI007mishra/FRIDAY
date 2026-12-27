"""Text-to-Speech (TTS) engine with stable single-worker playback, clean resampling, and instant barge-in."""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import subprocess
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from friday.audio.devices import resample_audio, select_output_samplerate

logger = logging.getLogger(__name__)

_EDGE_RETRY_COOLDOWN_S = 300.0  # Avoid stalling every utterance when Edge endpoint is unreachable


def sanitize_speech_text(text: str) -> str:
    """Clean markdown, code syntax, symbols, and raw stats so TTS sounds natural and conversational."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted. ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("`", "").replace("**", "").replace("__", "").replace("*", "")
    cleaned = cleaned.replace("->", " to ").replace("=>", " leads to ")
    cleaned = re.sub(r"\s*\|+\s*", ", ", cleaned)
    cleaned = re.sub(r"\n+", ". ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" .,")


def _normalize_and_envelope(samples: np.ndarray, sample_rate: int, volume: float) -> np.ndarray:
    """Apply consistent RMS loudness normalization, soft limiting, and 10ms fade-in/out to prevent clicks."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    # Remove DC offset
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms > 1e-4:
        # Target consistent conversational RMS (~0.14) without boosting quiet noise excessively
        gain = min(2.2, 0.14 / rms)
        arr = arr * gain

    # Apply user volume and gentle soft limiter (prevents clipping/distortion)
    arr = arr * max(0.0, min(float(volume), 1.0))
    peak = float(np.max(np.abs(arr)))
    if peak > 0.88:
        arr = np.tanh(arr / 0.88) * 0.88

    # Smooth 10ms cosine fade-in / fade-out removes start/stop pops
    fade_len = min(int(sample_rate * 0.01), arr.size // 4)
    if fade_len > 1:
        fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr[:fade_len] *= fade
        arr[-fade_len:] *= fade[::-1]
    return arr.astype(np.float32, copy=False)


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
    """Thread-safe single-worker TTS (Edge-TTS with circuit-breaker + offline Windows SAPI5)."""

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

        self._lock = threading.Lock()
        self._speaking = threading.Event()
        self._interrupt = threading.Event()
        self._generation = 0
        self._active_stream = None

        # Circuit breaker for Edge-TTS so offline/blocked networks never stall every utterance
        self._edge_disabled_until: float = 0.0
        self._last_error: str | None = None
        self._last_backend: str = "sapi5"

        # Two serialized stages: the next sentence is synthesized while the current one plays,
        # so streamed replies have no gap between sentences and speech never overlaps.
        self._queue: queue.Queue[tuple[int, str]] = queue.Queue()
        self._play_queue: queue.Queue[tuple[int, np.ndarray, int]] = queue.Queue(maxsize=2)
        self._pending = 0
        self._worker_started = False
        self._worker_thread: threading.Thread | None = None
        self._shutdown = False

        # Cache available SAPI voices once cleanly
        self._sapi_voices_cache: list[dict[str, str]] | None = None

    def _ensure_worker(self) -> None:
        with self._lock:
            if not self._worker_started and not self._shutdown:
                self._worker_started = True
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="friday-tts-worker",
                    daemon=True,
                )
                self._worker_thread.start()
                threading.Thread(target=self._play_loop, name="friday-tts-player", daemon=True).start()

    @property
    def last_backend(self) -> str:
        return self._last_backend

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def set_rate(self, words_per_minute: int) -> None:
        self._rate = max(80, min(int(words_per_minute), 350))

    def set_voice(self, voice_id: str) -> None:
        new_voice = voice_id.strip() or "edge:en-US-AriaNeural"
        self._voice_id = new_voice
        # Reset Edge circuit breaker if user explicitly re-selects a neural voice
        if new_voice.startswith("edge:"):
            self._edge_disabled_until = 0.0

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(float(volume), 1.0))

    def set_output_device(self, device_index: int | None) -> None:
        self._output_device_index = device_index

    def list_voices(self) -> list[dict[str, str]]:
        """List available neural Edge voices and cached offline Windows SAPI5 voices."""
        if self._sapi_voices_cache is None:
            sapi_list: list[dict[str, str]] = []
            try:
                import pythoncom
                import win32com.client

                pythoncom.CoInitialize()
                sp = None
                voices_col = None
                try:
                    sp = win32com.client.Dispatch("SAPI.SpVoice")
                    voices_col = sp.GetVoices()
                    for idx in range(voices_col.Count):
                        token = voices_col.Item(idx)
                        sapi_list.append(
                            {
                                "id": f"sapi:{token.Id}",
                                "name": f"Offline SAPI: {token.GetDescription()}",
                            }
                        )
                        del token
                finally:
                    del voices_col
                    del sp
                    pythoncom.CoUninitialize()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not enumerate SAPI voices: %s", exc)
            self._sapi_voices_cache = sapi_list
        return list(self.EDGE_VOICES) + list(self._sapi_voices_cache)

    def _preferred_sapi_token_id(self) -> str | None:
        """Prefer Microsoft Zira (natural female English) when available as SAPI fallback."""
        voices = [v for v in self.list_voices() if v["id"].startswith("sapi:")]
        for v in voices:
            if "zira" in v["name"].lower():
                return v["id"][len("sapi:") :]
        return voices[0]["id"][len("sapi:") :] if voices else None

    def stop(self) -> None:
        """Abort queued and active playback cleanly and immediately."""
        with self._lock:
            self._generation += 1
            self._interrupt.set()
            self._pending = 0
            self._speaking.clear()
            stream = self._active_stream
            # Drain any pending utterances so stale text never replays
            for pending in (self._queue, self._play_queue):
                while True:
                    try:
                        pending.get_nowait()
                    except queue.Empty:
                        break
        if stream is not None:
            try:
                stream.abort()
            except Exception:  # noqa: BLE001
                pass

    def shutdown(self) -> None:
        self._shutdown = True
        self.stop()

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

        # Fast reachability probe (1.0s) so unreachable Edge never stalls speech for 6s
        import socket

        with socket.create_connection(("speech.platform.bing.com", 443), timeout=1.2):
            pass

        # Fail fast if Edge endpoint stalls mid-stream
        mp3_bytes = asyncio.run(asyncio.wait_for(_fetch(), timeout=4.5))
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

        # Resolve preferred voice BEFORE CoInitialize so nested COM init/uninit never happens
        target_id = sapi_token_id or self._preferred_sapi_token_id()

        pythoncom.CoInitialize()
        voice = None
        stream = None
        fmt = None
        voices_col = None
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            sapi_rate = max(-6, min(6, int(round((self._rate - 185) / 25.0))))
            voice.Rate = sapi_rate
            if target_id:
                voices_col = voice.GetVoices()
                for idx in range(voices_col.Count):
                    token = voices_col.Item(idx)
                    if str(token.Id) == target_id:
                        voice.Voice = token
                        del token
                        break
                    del token
            stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
            fmt = stream.Format
            fmt.Type = 22  # SAFT22kHz16BitMono
            voice.AudioOutputStream = stream
            voice.Speak(text, 0)
            raw = bytes(stream.GetData())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, 22050
        finally:
            if voice is not None:
                try:
                    voice.AudioOutputStream = None
                except Exception:  # noqa: BLE001
                    pass
            del voices_col
            del fmt
            del stream
            del voice
            pythoncom.CoUninitialize()

    def _play_pcm(self, samples: np.ndarray, sample_rate: int, gen_id: int) -> None:
        if samples.size == 0 or self._interrupt.is_set() or gen_id != self._generation:
            return
        import sounddevice as sd

        retried_default = False
        device_idx = self._output_device_index

        while not self._interrupt.is_set() and gen_id == self._generation:
            target_sr = select_output_samplerate(device_idx, preferred_sr=48000)
            resampled = resample_audio(samples, orig_sr=sample_rate, target_sr=target_sr)
            ready = _normalize_and_envelope(resampled, target_sr, volume=self._volume)
            if ready.size == 0:
                return

            # 30ms blocks give smooth continuous playback + instant (<30ms) barge-in stop
            block = max(256, int(target_sr * 0.03))
            stream = None
            try:
                stream = sd.OutputStream(
                    samplerate=target_sr,
                    channels=1,
                    dtype="float32",
                    blocksize=block,
                    latency="low",
                    device=device_idx,
                )
                with self._lock:
                    if self._interrupt.is_set() or gen_id != self._generation:
                        stream.close()
                        return
                    self._active_stream = stream
                stream.start()

                for idx in range(0, len(ready), block):
                    if self._interrupt.is_set() or gen_id != self._generation:
                        break
                    chunk = ready[idx : idx + block]
                    if chunk.size < block:
                        # Pad final tail block with zeros so PortAudio never cuts off the last syllable
                        padded = np.zeros(block, dtype=np.float32)
                        padded[: chunk.size] = chunk
                        chunk = padded
                    stream.write(chunk.reshape(-1, 1))
                # Allow hardware buffer drain when not interrupted
                if not self._interrupt.is_set() and gen_id == self._generation:
                    time.sleep(0.04)
                self._last_error = None
                return
            except Exception as exc:  # noqa: BLE001
                if self._interrupt.is_set() or gen_id != self._generation:
                    return
                self._last_error = f"Audio output error: {exc}"
                logger.warning("TTS OutputStream error on device %s: %s", device_idx, exc)
                if not retried_default and device_idx is not None:
                    retried_default = True
                    device_idx = None
                    self._output_device_index = None
                    continue
                return
            finally:
                with self._lock:
                    if self._active_stream is stream:
                        self._active_stream = None
                if stream is not None:
                    try:
                        stream.stop()
                        stream.close()
                    except Exception:  # noqa: BLE001
                        pass

    def _synthesize(self, clean_text: str) -> tuple[np.ndarray, int]:
        if self._voice_id.startswith("sapi:"):
            self._last_backend = "sapi5"
            return self._synthesize_sapi(clean_text, self._voice_id[len("sapi:") :])

        # Skip Edge-TTS temporarily if it recently failed (prevents multi-second lag per turn)
        if time.monotonic() >= self._edge_disabled_until:
            edge_name = self._voice_id[len("edge:") :] if self._voice_id.startswith("edge:") else self._voice_id
            try:
                pcm, sr = self._synthesize_edge(clean_text, edge_name)
                if pcm.size > 0:
                    self._last_backend = f"edge:{edge_name}"
                    return pcm, sr
            except Exception as exc:  # noqa: BLE001
                self._edge_disabled_until = time.monotonic() + _EDGE_RETRY_COOLDOWN_S
                self._last_error = f"Edge neural TTS unavailable; using local Windows voice ({exc})"
                logger.info(
                    "Edge TTS unavailable (%s); switching to local Windows SAPI5 for %.0fs.",
                    exc,
                    _EDGE_RETRY_COOLDOWN_S,
                )

        self._last_backend = "sapi5"
        return self._synthesize_sapi(clean_text)

    def _run_utterance(self, clean_text: str, gen_id: int) -> None:
        if not clean_text or gen_id != self._generation or self._interrupt.is_set():
            return
        self._speaking.set()
        try:
            pcm, sr = self._synthesize(clean_text)
            if gen_id != self._generation or self._interrupt.is_set():
                return
            self._play_pcm(pcm, sr, gen_id)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"TTS error: {exc}"
            logger.warning("TTS playback error: %s", exc)
        finally:
            if gen_id == self._generation:
                self._speaking.clear()

    def _mark_finished(self, gen_id: int) -> None:
        with self._lock:
            if gen_id == self._generation:
                self._pending = max(0, self._pending - 1)
                if self._pending == 0:
                    self._speaking.clear()

    def _worker_loop(self) -> None:
        """Stage 1: turn queued sentences into audio."""
        while not self._shutdown:
            try:
                gen_id, clean_text = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if gen_id != self._generation:
                continue
            try:
                pcm, sr = self._synthesize(clean_text)
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"TTS error: {exc}"
                logger.warning("TTS synthesis error: %s", exc)
                self._mark_finished(gen_id)
                continue
            while gen_id == self._generation and not self._shutdown:
                try:
                    self._play_queue.put((gen_id, pcm, sr), timeout=0.2)
                    break
                except queue.Full:
                    continue

    def _play_loop(self) -> None:
        """Stage 2: play synthesized audio in order."""
        while not self._shutdown:
            try:
                gen_id, pcm, sr = self._play_queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if gen_id != self._generation:
                continue
            try:
                self._play_pcm(pcm, sr, gen_id)
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"TTS error: {exc}"
                logger.warning("TTS playback error: %s", exc)
            finally:
                self._mark_finished(gen_id)

    def begin_reply(self) -> int:
        """Interrupt current speech and open a new reply; returns its token for enqueue()."""
        self.stop()
        with self._lock:
            self._interrupt.clear()
            return self._generation

    def enqueue(self, text: str, reply_id: int) -> bool:
        """Queue one sentence of a reply. Ignored once that reply was interrupted."""
        clean = sanitize_speech_text(text)
        if not clean:
            return True
        self._ensure_worker()
        with self._lock:
            if reply_id != self._generation:
                return False
            self._pending += 1
            self._speaking.set()
            self._queue.put_nowait((reply_id, clean))
        return True

    def speak(self, text: str, blocking: bool = False) -> None:
        clean = sanitize_speech_text(text)
        if not clean:
            return
        reply_id = self.begin_reply()
        if blocking:
            self._run_utterance(clean, reply_id)
        else:
            self.enqueue(clean, reply_id)


class Pyttsx3TTS(UnifiedWindowsTTS):
    """Backwards-compatible alias providing reliable Windows SAPI5 + Edge TTS."""

    def __init__(self, rate: int = 185, voice_id: str | None = None) -> None:
        super().__init__(rate=rate, voice_id=voice_id or "sapi:")
