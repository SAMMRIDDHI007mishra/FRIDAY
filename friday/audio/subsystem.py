"""Coordinated real-time voice interaction subsystem for FRIDAY."""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from friday.audio.devices import resample_audio, select_capture_samplerate
from friday.audio.stt import AutoSTT, STTBackend
from friday.audio.tts import TTSBackend, UnifiedWindowsTTS
from friday.audio.vad import EnergyVAD, detect_wake_word
from friday.engine import FridayEngine
from friday.events import EventBus
from friday.models import EngineResponse

logger = logging.getLogger(__name__)


class VoiceMode(str, Enum):
    """User-selectable microphone interaction modes."""

    OFF = "off"
    PUSH_TO_TALK = "push_to_talk"
    WAKE_WORD = "wake_word"
    CONTINUOUS = "continuous"


def _microphone_error(exc: Exception) -> str:
    if isinstance(exc, ImportError):
        return "Voice input isn't installed yet. Run: python -m pip install -r requirements.txt"
    return f"Microphone unavailable: {exc}"


class VoiceState(str, Enum):
    """Real-time lifecycle state of the voice pipeline."""

    IDLE = "idle"
    LISTENING = "listening"
    RECORDING_PTT = "recording_ptt"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass
class VoiceConfig:
    """Configurable voice settings."""

    sample_rate: int = 16000
    chunk_duration_s: float = 0.1
    silence_chunks_to_commit: int = 8
    pre_roll_chunks: int = 5
    max_utterance_seconds: float = 15.0
    energy_threshold: float = 0.005
    speech_rate: int = 185
    volume: float = 0.95
    speak_replies: bool = True
    wake_word: str = "friday"
    input_device_index: int | None = None
    output_device_index: int | None = None
    voice_id: str | None = None


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_MIN_SPOKEN_CHARS = 24


class ReplySpeaker:
    """Speaks a streamed reply sentence by sentence instead of waiting for the full text."""

    def __init__(self, voice: VoiceSubsystem) -> None:
        self._voice = voice
        self._buffer = ""
        self._streams = hasattr(voice.tts, "enqueue") and hasattr(voice.tts, "begin_reply")
        self._reply_id = voice.tts.begin_reply() if self._streams else 0

    def feed(self, chunk: str) -> None:
        self._buffer += chunk
        # Hold back while inside a code block so it is summarized, not read out.
        if not self._streams or self._buffer.count("```") % 2:
            return
        cut = 0
        for match in _SENTENCE_END.finditer(self._buffer):
            if match.end() - cut >= _MIN_SPOKEN_CHARS:
                self._say(self._buffer[cut : match.end()])
                cut = match.end()
        self._buffer = self._buffer[cut:]

    def flush(self) -> None:
        text, self._buffer = self._buffer, ""
        self._say(text)

    def _say(self, text: str) -> None:
        if not text.strip():
            return
        if not self._voice.tts.is_speaking():
            self._voice._speaking_started_at = time.monotonic()
        if self._streams:
            self._voice.tts.enqueue(text, self._reply_id)
        else:
            self._voice.tts.speak(text, blocking=False)


class VoiceSubsystem:
    """Manages opt-in mic listening, VAD, wake-word detection, STT, TTS, and interruption."""

    def __init__(
        self,
        engine: FridayEngine,
        stt: STTBackend | None = None,
        tts: TTSBackend | None = None,
        config: VoiceConfig | None = None,
        on_transcript: Callable[[str, EngineResponse | None], None] | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.engine = engine
        self.event_bus = event_bus or getattr(engine, "event_bus", None)
        self.config = config or VoiceConfig(wake_word=engine.assistant_name.lower())
        self.stt: STTBackend = stt or AutoSTT()
        self.tts: TTSBackend = tts or UnifiedWindowsTTS(
            rate=self.config.speech_rate,
            voice_id=self.config.voice_id,
            volume=self.config.volume,
            output_device_index=self.config.output_device_index,
        )
        self.vad = EnergyVAD(energy_threshold=self.config.energy_threshold)
        self.on_transcript = on_transcript

        self.mode: VoiceMode = VoiceMode.OFF
        self.mic_active: bool = False
        self.last_error: str | None = None
        self.last_transcript: str = ""
        self.current_level: float = 0.0
        self._processing: bool = False
        self._speaking_started_at: float = 0.0
        self._speaking_ended_at: float = 0.0
        self._was_speaking: bool = False

        self._stop_event = threading.Event()
        self._session_lock = threading.RLock()
        self._listener_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None

        # Interactive Push-to-Talk stream state
        self._ptt_lock = threading.Lock()
        self._ptt_stream = None
        self._ptt_chunks: list[np.ndarray] = []
        self._ptt_samplerate: int = self.config.sample_rate
        self._ptt_active: bool = False

    @property
    def state(self) -> VoiceState:
        if self.last_error and not self.mic_active and not self._ptt_active:
            return VoiceState.ERROR
        if self._ptt_active:
            return VoiceState.RECORDING_PTT
        if self._processing:
            return VoiceState.PROCESSING
        if self.tts.is_speaking():
            return VoiceState.SPEAKING
        if self.mic_active:
            return VoiceState.LISTENING
        return VoiceState.IDLE

    def status(self) -> dict[str, object]:
        """Return real-time voice subsystem status for UI/diagnostics."""
        voices = self.tts.list_voices() if hasattr(self.tts, "list_voices") else []
        return {
            "mode": self.mode.value,
            "state": self.state.value,
            "mic_active": self.mic_active,
            "ptt_active": self._ptt_active,
            "is_speaking": self.tts.is_speaking(),
            "speak_replies": self.config.speak_replies,
            "wake_word": self.config.wake_word,
            "speech_rate": self.config.speech_rate,
            "volume": self.config.volume,
            "energy_threshold": round(self.vad.energy_threshold, 4),
            "current_level": round(self.current_level, 4),
            "input_device_index": self.config.input_device_index,
            "output_device_index": self.config.output_device_index,
            "voice_id": self.config.voice_id or "edge:en-US-AriaNeural",
            "tts_backend": getattr(self.tts, "last_backend", "sapi5"),
            "stt_backend": getattr(self.stt, "name", self.stt.__class__.__name__),
            "last_error": self.last_error or getattr(self.tts, "last_error", None),
            "last_transcript": self.last_transcript,
            "voices": voices,
        }

    def configure(
        self,
        *,
        speech_rate: int | None = None,
        volume: float | None = None,
        energy_threshold: float | None = None,
        speak_replies: bool | None = None,
        wake_word: str | None = None,
        input_device_index: int | None = None,
        output_device_index: int | None = None,
        voice_id: str | None = None,
        update_input_device: bool = False,
        update_output_device: bool = False,
    ) -> None:
        """Apply live audio configuration changes safely."""
        if speech_rate is not None:
            self.config.speech_rate = max(80, min(int(speech_rate), 350))
            self.tts.set_rate(self.config.speech_rate)
        if volume is not None:
            self.config.volume = max(0.0, min(float(volume), 1.0))
            if hasattr(self.tts, "set_volume"):
                self.tts.set_volume(self.config.volume)
        if energy_threshold is not None:
            val = max(0.001, min(float(energy_threshold), 0.25))
            self.config.energy_threshold = val
            self.vad.energy_threshold = val
        if speak_replies is not None:
            self.config.speak_replies = bool(speak_replies)
        if wake_word is not None and wake_word.strip():
            self.config.wake_word = wake_word.strip().lower()
        if voice_id is not None and voice_id.strip():
            self.config.voice_id = voice_id.strip()
            self.tts.set_voice(self.config.voice_id)
        if update_output_device:
            self.config.output_device_index = output_device_index
            if hasattr(self.tts, "set_output_device"):
                self.tts.set_output_device(output_device_index)
        if update_input_device and input_device_index != self.config.input_device_index:
            self.config.input_device_index = input_device_index
            if self.mic_active and self.mode in (VoiceMode.WAKE_WORD, VoiceMode.CONTINUOUS):
                current_mode = self.mode
                self.stop_listening()
                self.start_listening(current_mode)

    def interrupt_speech(self) -> None:
        """Immediately stop FRIDAY's current spoken response."""
        was_speaking = self.tts.is_speaking()
        self.tts.stop()
        if was_speaking:
            self._speaking_ended_at = time.monotonic()
            if self.event_bus is not None:
                self.event_bus.publish("speech_interrupted", "voice", {})

    def speak_reply(self, text: str, blocking: bool = False) -> None:
        """Speak text aloud if spoken replies are enabled, tracking start time for barge-in guard."""
        if not self.config.speak_replies or not text.strip():
            return
        self._speaking_started_at = time.monotonic()
        self.tts.speak(text, blocking=blocking)

    def start_reply(self) -> ReplySpeaker | None:
        """Begin speaking a reply that is still being generated (None when speech is off)."""
        return ReplySpeaker(self) if self.config.speak_replies else None

    def process_audio_segment(
        self,
        audio_samples: np.ndarray,
        speak_reply: bool = True,
        sample_rate: int | None = None,
    ) -> tuple[str, EngineResponse | None]:
        """Transcribe an audio segment, apply wake-word rules if enabled, and route to FridayEngine."""
        sr = sample_rate or self.config.sample_rate
        mono = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        if sr != 16000 and mono.size > 0:
            mono = resample_audio(mono, orig_sr=sr, target_sr=16000)

        self._processing = True
        try:
            transcript = self.stt.transcribe(mono, sample_rate=16000).strip()
            self.last_transcript = transcript
            if not transcript:
                return "", None

            if self.event_bus is not None:
                self.event_bus.publish("speech_received", "voice", {"transcript": transcript, "mode": self.mode.value})

            command_text = transcript
            if self.mode == VoiceMode.WAKE_WORD:
                triggered, extracted = detect_wake_word(transcript, wake_word=self.config.wake_word)
                if not triggered:
                    if self.on_transcript is not None:
                        self.on_transcript(transcript, None)
                    return transcript, None
                if self.event_bus is not None:
                    self.event_bus.publish(
                        "wake_word_detected",
                        "voice",
                        {"wake_word": self.config.wake_word, "transcript": transcript, "command": extracted},
                    )
                command_text = extracted or "hello"

            # Natural interruption: stop previous speech before replying.
            if self.tts.is_speaking():
                self.interrupt_speech()

            response = self.engine.process_command(command_text)
            if speak_reply and self.config.speak_replies and response.text:
                self._speaking_started_at = time.monotonic()
                self.tts.speak(response.text, blocking=False)

            if self.on_transcript is not None:
                self.on_transcript(transcript, response)

            return transcript, response
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"Voice processing failed: {exc}"
            logger.exception("Voice processing error")
            return "", None
        finally:
            self._processing = False

    def start_ptt_recording(self) -> bool:
        """Begin interactive push-to-talk capture until stop_ptt_recording() is called."""
        with self._ptt_lock:
            if self._ptt_active:
                return True
            self.last_error = None
            if self.tts.is_speaking():
                self.tts.stop()
            # Pause continuous listener briefly if active to avoid device conflict
            if self.mic_active:
                self.stop_listening()

            capture_sr = select_capture_samplerate(self.config.input_device_index, self.config.sample_rate)
            self._ptt_samplerate = capture_sr
            self._ptt_chunks = []

            def _cb(indata: np.ndarray, _frames: int, _time_info, status) -> None:
                if status:
                    logger.debug("PTT audio status: %s", status)
                chunk = indata[:, 0].copy()
                self.current_level = self.vad.compute_rms(chunk)
                self._ptt_chunks.append(chunk)

            try:
                import sounddevice as sd

                stream = sd.InputStream(
                    samplerate=capture_sr,
                    channels=1,
                    dtype="float32",
                    blocksize=max(256, int(capture_sr * 0.05)),
                    device=self.config.input_device_index,
                    callback=_cb,
                )
                stream.start()
            except Exception as exc:  # noqa: BLE001
                self.last_error = _microphone_error(exc)
                logger.warning("PTT microphone start failed: %s", exc)
                self._ptt_active = False
                return False

            self._ptt_stream = stream
            self._ptt_active = True
            self.mode = VoiceMode.PUSH_TO_TALK
            return True

    def stop_ptt_recording(self, speak_reply: bool = True) -> tuple[str, EngineResponse | None]:
        """Stop interactive push-to-talk capture and transcribe/execute the utterance."""
        with self._ptt_lock:
            stream = self._ptt_stream
            chunks = list(self._ptt_chunks)
            sr = self._ptt_samplerate
            self._ptt_stream = None
            self._ptt_chunks = []
            self._ptt_active = False
            self.current_level = 0.0

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass

        if not chunks:
            return "", None
        segment = np.concatenate(chunks)
        return self.process_audio_segment(segment, speak_reply=speak_reply, sample_rate=sr)

    def record_push_to_talk(self, duration_seconds: float = 4.0) -> tuple[str, EngineResponse | None]:
        """Explicitly capture one fixed-duration microphone utterance for push-to-talk interaction."""
        if self.tts.is_speaking():
            self.tts.stop()
        self.last_error = None
        capture_sr = select_capture_samplerate(self.config.input_device_index, self.config.sample_rate)
        frames = int(capture_sr * max(0.5, min(duration_seconds, 30.0)))
        self._ptt_active = True
        try:
            import sounddevice as sd

            recording = sd.rec(
                frames,
                samplerate=capture_sr,
                channels=1,
                dtype="float32",
                device=self.config.input_device_index,
            )
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"Microphone capture failed: {exc}"
            logger.warning("Push-to-talk recording failed: %s", exc)
            return "", None
        finally:
            self._ptt_active = False

        mono = recording.reshape(-1)
        return self.process_audio_segment(mono, speak_reply=True, sample_rate=capture_sr)

    def start_listening(self, mode: VoiceMode = VoiceMode.WAKE_WORD) -> None:
        """Start background microphone monitoring (only when explicitly requested by user)."""
        if mode == VoiceMode.OFF:
            self.stop_listening()
            return
        if mode == VoiceMode.PUSH_TO_TALK:
            self.stop_listening()
            self.mode = VoiceMode.PUSH_TO_TALK
            return

        if self.mic_active:
            self.mode = mode
            return

        with self._session_lock:
            # Each session owns its stop signal and queues, so a thread that is still winding down
            # from the previous session can never be revived or steal this session's audio.
            stop = threading.Event()
            audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
            utterance_q: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=4)
            self._stop_event.set()
            self._stop_event = stop
            self.last_error = None
            self.mode = mode
            self.mic_active = True
            self._worker_thread = threading.Thread(
                target=self._process_worker, args=(stop, utterance_q), name="friday-voice-worker", daemon=True
            )
            self._listener_thread = threading.Thread(
                target=self._listen_loop, args=(stop, audio_q, utterance_q), name="friday-voice-listener", daemon=True
            )
            self._worker_thread.start()
            self._listener_thread.start()

    def stop_listening(self) -> None:
        """Stop microphone capture immediately and reset indicator."""
        with self._session_lock:
            self._stop_event.set()
            self.mic_active = False
            self.current_level = 0.0
            self.mode = VoiceMode.OFF
        self.tts.stop()
        if self._ptt_active:
            with self._ptt_lock:
                if self._ptt_stream is not None:
                    try:
                        self._ptt_stream.stop()
                        self._ptt_stream.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._ptt_stream = None
                self._ptt_chunks = []
                self._ptt_active = False

    def _process_worker(
        self, stop: threading.Event, utterance_q: queue.Queue[tuple[np.ndarray, int]]
    ) -> None:
        while not stop.is_set():
            try:
                segment, capture_sr = utterance_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if stop.is_set():
                break
            self.process_audio_segment(segment, speak_reply=True, sample_rate=capture_sr)

    def _listen_loop(
        self,
        stop: threading.Event,
        audio_q: queue.Queue[np.ndarray],
        utterance_q: queue.Queue[tuple[np.ndarray, int]],
    ) -> None:
        retried_default = False
        while not stop.is_set():
            capture_sr = select_capture_samplerate(self.config.input_device_index, self.config.sample_rate)
            blocksize = max(256, int(capture_sr * self.config.chunk_duration_s))
            max_chunks = max(5, int(self.config.max_utterance_seconds / self.config.chunk_duration_s))

            def _callback(indata: np.ndarray, _frames: int, _time_info, status) -> None:
                if status:
                    logger.debug("Audio input status: %s", status)
                chunk = indata[:, 0].copy()
                try:
                    audio_q.put_nowait(chunk)
                except queue.Full:
                    try:
                        audio_q.get_nowait()
                        audio_q.put_nowait(chunk)
                    except queue.Empty:
                        pass

            pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.config.pre_roll_chunks))
            speech_buffer: list[np.ndarray] = []
            silent_chunks = 0

            try:
                import sounddevice as sd

                with sd.InputStream(
                    samplerate=capture_sr,
                    channels=1,
                    dtype="float32",
                    blocksize=blocksize,
                    device=self.config.input_device_index,
                    callback=_callback,
                ):
                    while not stop.is_set():
                        try:
                            chunk = audio_q.get(timeout=0.3)
                        except queue.Empty:
                            continue

                        rms = self.vad.compute_rms(chunk)
                        self.current_level = rms

                        # While FRIDAY is speaking (or right after), require higher threshold to prevent echo loops.
                        speaking_now = self.tts.is_speaking()
                        if self._was_speaking and not speaking_now:
                            self._speaking_ended_at = time.monotonic()
                        self._was_speaking = speaking_now

                        if speaking_now:
                            if time.monotonic() - self._speaking_started_at < 0.45:
                                continue
                            barge_in_thresh = max(self.vad.energy_threshold * 2.5, 0.04)
                            is_speech = rms >= barge_in_thresh
                        elif time.monotonic() - self._speaking_ended_at < 0.45:
                            continue
                        else:
                            is_speech = rms >= self.vad.energy_threshold

                        if is_speech:
                            if speaking_now:
                                self.interrupt_speech()
                            if not speech_buffer and pre_roll:
                                speech_buffer.extend(pre_roll)
                            speech_buffer.append(chunk)
                            silent_chunks = 0
                        elif speech_buffer:
                            speech_buffer.append(chunk)
                            silent_chunks += 1
                            if (
                                silent_chunks >= self.config.silence_chunks_to_commit
                                or len(speech_buffer) >= max_chunks
                            ):
                                segment = np.concatenate(speech_buffer)
                                speech_buffer.clear()
                                silent_chunks = 0
                                pre_roll.clear()
                                try:
                                    utterance_q.put_nowait((segment, capture_sr))
                                except queue.Full:
                                    logger.debug("Dropped utterance because processing queue is full.")
                        else:
                            pre_roll.append(chunk)

                        if len(speech_buffer) >= max_chunks:
                            segment = np.concatenate(speech_buffer)
                            speech_buffer.clear()
                            silent_chunks = 0
                            pre_roll.clear()
                            try:
                                utterance_q.put_nowait((segment, capture_sr))
                            except queue.Full:
                                pass
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("Audio listener error: %s", exc)
                if (
                    not retried_default
                    and self.config.input_device_index is not None
                    and not stop.is_set()
                ):
                    retried_default = True
                    self.last_error = f"Selected microphone disconnected ({exc}); switching to default mic."
                    self.config.input_device_index = None
                    continue
                self.last_error = _microphone_error(exc)
                break

        with self._session_lock:
            # Only the current session may change shared state; a superseded one exits silently.
            if self._stop_event is stop and not stop.is_set():
                stop.set()
                self.mic_active = False
                self.current_level = 0.0
                self.mode = VoiceMode.OFF
