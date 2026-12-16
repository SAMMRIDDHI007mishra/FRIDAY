"""Coordinated real-time voice interaction subsystem for FRIDAY."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from friday.audio.stt import FasterWhisperSTT, STTBackend
from friday.audio.tts import Pyttsx3TTS, TTSBackend
from friday.audio.vad import EnergyVAD, detect_wake_word
from friday.engine import FridayEngine
from friday.models import EngineResponse

logger = logging.getLogger(__name__)


class VoiceMode(str, Enum):
    """User-selectable microphone interaction modes."""

    OFF = "off"
    PUSH_TO_TALK = "push_to_talk"
    WAKE_WORD = "wake_word"
    CONTINUOUS = "continuous"


@dataclass
class VoiceConfig:
    """Configurable voice settings."""

    sample_rate: int = 16000
    chunk_duration_s: float = 0.25
    silence_chunks_to_commit: int = 4
    energy_threshold: float = 0.015
    speech_rate: int = 185
    wake_word: str = "friday"
    input_device_index: int | None = None
    output_device_index: int | None = None
    voice_id: str | None = None


class VoiceSubsystem:
    """Manages opt-in mic listening, VAD, wake-word detection, STT, TTS, and interruption."""

    def __init__(
        self,
        engine: FridayEngine,
        stt: STTBackend | None = None,
        tts: TTSBackend | None = None,
        config: VoiceConfig | None = None,
        on_transcript: Callable[[str, EngineResponse], None] | None = None,
    ) -> None:
        self.engine = engine
        self.config = config or VoiceConfig(wake_word=engine.assistant_name.lower())
        self.stt: STTBackend = stt or FasterWhisperSTT()
        self.tts: TTSBackend = tts or Pyttsx3TTS(
            rate=self.config.speech_rate,
            voice_id=self.config.voice_id,
        )
        self.vad = EnergyVAD(energy_threshold=self.config.energy_threshold)
        self.on_transcript = on_transcript

        self.mode: VoiceMode = VoiceMode.OFF
        self.mic_active: bool = False
        self._stop_event = threading.Event()
        self._listener_thread: threading.Thread | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def status(self) -> dict[str, object]:
        """Return real-time voice subsystem status for UI/diagnostics."""
        return {
            "mode": self.mode.value,
            "mic_active": self.mic_active,
            "is_speaking": self.tts.is_speaking(),
            "wake_word": self.config.wake_word,
            "speech_rate": self.config.speech_rate,
            "input_device_index": self.config.input_device_index,
        }

    def interrupt_speech(self) -> None:
        """Immediately stop FRIDAY's current spoken response."""
        self.tts.stop()

    def process_audio_segment(
        self,
        audio_samples: np.ndarray,
        speak_reply: bool = True,
    ) -> tuple[str, EngineResponse | None]:
        """Transcribe an audio segment, apply wake-word rules if enabled, and route to FridayEngine."""
        transcript = self.stt.transcribe(audio_samples, sample_rate=self.config.sample_rate).strip()
        if not transcript:
            return "", None

        command_text = transcript
        if self.mode == VoiceMode.WAKE_WORD:
            triggered, extracted = detect_wake_word(transcript, wake_word=self.config.wake_word)
            if not triggered:
                return transcript, None
            command_text = extracted or "hello"

        # Natural interruption: stop previous speech before replying.
        if self.tts.is_speaking():
            self.tts.stop()

        response = self.engine.process_command(command_text)
        if speak_reply and response.text:
            self.tts.speak(response.text, blocking=False)

        if self.on_transcript is not None:
            self.on_transcript(transcript, response)

        return transcript, response

    def record_push_to_talk(self, duration_seconds: float = 4.0) -> tuple[str, EngineResponse | None]:
        """Explicitly capture one microphone utterance for push-to-talk interaction."""
        import sounddevice as sd

        frames = int(self.config.sample_rate * max(0.5, min(duration_seconds, 30.0)))
        self.mic_active = True
        try:
            recording = sd.rec(
                frames,
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                device=self.config.input_device_index,
            )
            sd.wait()
        finally:
            self.mic_active = False

        mono = recording.reshape(-1)
        return self.process_audio_segment(mono, speak_reply=True)

    def start_listening(self, mode: VoiceMode = VoiceMode.WAKE_WORD) -> None:
        """Start background microphone monitoring (only when explicitly requested by user)."""
        if mode == VoiceMode.OFF:
            self.stop_listening()
            return
        if self.mic_active:
            self.mode = mode
            return

        self.mode = mode
        self._stop_event.clear()
        self.mic_active = True
        self._listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listener_thread.start()

    def stop_listening(self) -> None:
        """Stop microphone capture immediately and reset indicator."""
        self._stop_event.set()
        self.mic_active = False
        self.mode = VoiceMode.OFF
        self.tts.stop()

    def _listen_loop(self) -> None:
        import sounddevice as sd

        blocksize = int(self.config.sample_rate * self.config.chunk_duration_s)

        def _callback(indata: np.ndarray, _frames: int, _time_info, status) -> None:
            if status:
                logger.debug("Audio input status: %s", status)
            self._audio_queue.put(indata[:, 0].copy())

        speech_buffer: list[np.ndarray] = []
        silent_chunks = 0

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=blocksize,
                device=self.config.input_device_index,
                callback=_callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        chunk = self._audio_queue.get(timeout=0.3)
                    except queue.Empty:
                        continue

                    if self.vad.is_speech(chunk):
                        # Barge-in: user started speaking while FRIDAY is talking
                        if self.tts.is_speaking():
                            self.tts.stop()
                        speech_buffer.append(chunk)
                        silent_chunks = 0
                    elif speech_buffer:
                        speech_buffer.append(chunk)
                        silent_chunks += 1
                        if silent_chunks >= self.config.silence_chunks_to_commit:
                            segment = np.concatenate(speech_buffer)
                            speech_buffer.clear()
                            silent_chunks = 0
                            self.process_audio_segment(segment, speak_reply=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Audio listener stopped due to device error: %s", exc)
        finally:
            self.mic_active = False
            if self._stop_event.is_set():
                self.mode = VoiceMode.OFF
