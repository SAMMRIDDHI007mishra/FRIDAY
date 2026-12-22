"""Local Speech-to-Text (STT) backends with Windows App-Control compatibility."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import wave
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from friday.audio.devices import resample_audio

logger = logging.getLogger(__name__)

_HALLUCINATION_PHRASES = frozenset(
    {
        "[blank_audio]",
        "(blank audio)",
        "(silence)",
        "[silence]",
        "thank you.",
        "thanks for watching.",
        "you",
    }
)


def _normalize_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray(audio, dtype=np.float32)
    if np.issubdtype(audio.dtype, np.integer):
        arr = arr / 32768.0
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    arr = arr.reshape(-1)
    if sample_rate != 16000:
        arr = resample_audio(arr, orig_sr=sample_rate, target_sr=16000)
    return arr


class STTBackend(ABC):
    """Abstract Speech-to-Text interface."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a mono PCM audio array into text."""


class OnnxWhisperSTT(STTBackend):
    """Local Whisper inference powered by onnx-asr and Microsoft-signed onnxruntime."""

    def __init__(self, model_name: str = "onnx-community/whisper-tiny.en") -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self._load_error: str | None = None

    @property
    def name(self) -> str:
        return f"onnx-asr ({self.model_name})"

    def is_available(self) -> bool:
        try:
            import onnx_asr  # noqa: F401
            import onnxruntime  # noqa: F401

            return self._load_error is None
        except Exception:  # noqa: BLE001
            return False

    def _ensure_model(self):
        with self._lock:
            if self._model is None:
                import onnx_asr

                logger.info("Loading local ONNX Whisper model '%s'...", self.model_name)
                self._model = onnx_asr.load_model(self.model_name)
            return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        arr = _normalize_mono_16k(audio, sample_rate)
        if arr.size < 1600:
            return ""
        # Skip truly silent segments while allowing quiet laptop microphones through.
        arr = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(np.square(arr))))
        if rms < 0.0008:
            return ""

        # Automatic peak gain normalization so soft speech transcribes accurately on digital mic arrays
        peak = float(np.max(np.abs(arr)))
        if peak > 0.005 and peak < 0.55:
            gain = min(20.0, 0.72 / peak)
            arr = np.clip(arr * gain, -1.0, 1.0).astype(np.float32, copy=False)

        try:
            model = self._ensure_model()
            text = str(model.recognize(arr, sample_rate=16000) or "").strip()
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.warning("OnnxWhisperSTT failed: %s", exc)
            raise

        if text.lower() in _HALLUCINATION_PHRASES and rms < 0.004:
            return ""
        return text


class FasterWhisperSTT(STTBackend):
    """Optional CTranslate2 Whisper backend (unavailable if OS App Control blocks av/ctranslate2)."""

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

    @property
    def name(self) -> str:
        return f"faster-whisper ({self.model_size})"

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except Exception:  # noqa: BLE001
            return False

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
        arr = _normalize_mono_16k(audio, sample_rate)
        if arr.size == 0:
            return ""

        model = self._ensure_model()
        segments, _info = model.transcribe(arr, beam_size=1, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


class WindowsSpeechSTT(STTBackend):
    """Offline zero-download fallback using built-in Windows System.Speech.Recognition."""

    @property
    def name(self) -> str:
        return "windows-system-speech"

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        arr = _normalize_mono_16k(audio, sample_rate)
        if arr.size < 1600:
            return ""
        pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)

        try:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm16.tobytes())

            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine"
                "((New-Object System.Globalization.CultureInfo('en-US'))); "
                "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
                f"$rec.SetInputToWaveFile('{str(wav_path).replace(chr(39), chr(39)*2)}'); "
                "$res = $rec.Recognize(); "
                "$rec.Dispose(); "
                "if ($null -ne $res) { Write-Output $res.Text }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("WindowsSpeechSTT failed: %s", exc)
            return ""
        finally:
            wav_path.unlink(missing_ok=True)


class AutoSTT(STTBackend):
    """Selects the best working local STT backend with automatic fallback."""

    def __init__(self) -> None:
        self._onnx = OnnxWhisperSTT()
        self._faster = FasterWhisperSTT()
        self._win = WindowsSpeechSTT()
        self._active: STTBackend = self._pick_initial_backend()

    def _pick_initial_backend(self) -> STTBackend:
        if self._onnx.is_available():
            return self._onnx
        if self._faster.is_available():
            return self._faster
        return self._win

    @property
    def name(self) -> str:
        return self._active.name

    def warmup(self) -> None:
        """Pre-load the active STT model so first spoken command has low latency."""
        if isinstance(self._active, OnnxWhisperSTT):
            try:
                self._active._ensure_model()
            except Exception as exc:  # noqa: BLE001
                logger.warning("ONNX Whisper warmup failed (%s); falling back to Windows Speech.", exc)
                self._active = self._win

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        try:
            return self._active.transcribe(audio, sample_rate=sample_rate)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Primary STT '%s' failed (%s); falling back to WindowsSpeechSTT.", self._active.name, exc)
            self._active = self._win
            return self._win.transcribe(audio, sample_rate=sample_rate)
