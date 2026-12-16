"""Tests for FRIDAY's real-time voice subsystem (VAD, wake word, interruption, routing)."""

from pathlib import Path

import numpy as np

from friday import FridayEngine
from friday.audio import (
    EnergyVAD,
    STTBackend,
    TTSBackend,
    VoiceConfig,
    VoiceMode,
    VoiceSubsystem,
    detect_wake_word,
    list_input_devices,
    list_output_devices,
)


class MockSTT(STTBackend):
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        return self.transcript


class MockTTS(TTSBackend):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stopped_count = 0
        self._speaking = False
        self.rate = 185
        self.voice_id = ""

    def speak(self, text: str, blocking: bool = False) -> None:
        self._speaking = True
        self.spoken.append(text)

    def stop(self) -> None:
        self.stopped_count += 1
        self._speaking = False

    def is_speaking(self) -> bool:
        return self._speaking

    def set_rate(self, words_per_minute: int) -> None:
        self.rate = words_per_minute

    def set_voice(self, voice_id: str) -> None:
        self.voice_id = voice_id


def test_energy_vad_distinguishes_silence_from_speech() -> None:
    vad = EnergyVAD(energy_threshold=0.02)
    silence = np.zeros(1600, dtype=np.float32)
    speech = np.full(1600, 0.1, dtype=np.float32)

    assert vad.is_speech(silence) is False
    assert vad.is_speech(speech) is True


def test_detect_wake_word_variants() -> None:
    assert detect_wake_word("Hey FRIDAY, what time is it?", "friday") == (True, "what time is it?")
    assert detect_wake_word("FRIDAY", "friday") == (True, "")
    assert detect_wake_word("Good morning, FRIDAY.", "friday") == (True, "Good morning, FRIDAY.")
    assert detect_wake_word("what is the weather today", "friday") == (False, "")


def test_voice_subsystem_wake_word_interruption_and_routing(tmp_path: Path) -> None:
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )
    tts = MockTTS()
    tts._speaking = True  # Simulate FRIDAY mid-sentence before interruption

    # Non-wake-word utterance is ignored in WAKE_WORD mode
    voice_ignored = VoiceSubsystem(
        engine=engine,
        stt=MockSTT("random background chatter"),
        tts=tts,
        config=VoiceConfig(wake_word="friday"),
    )
    voice_ignored.mode = VoiceMode.WAKE_WORD
    transcript, response = voice_ignored.process_audio_segment(np.ones(400, dtype=np.float32))
    assert transcript == "random background chatter"
    assert response is None
    assert tts.stopped_count == 0

    # Wake-word utterance interrupts active speech and executes command
    voice_cmd = VoiceSubsystem(
        engine=engine,
        stt=MockSTT("Hey FRIDAY what is the date"),
        tts=tts,
        config=VoiceConfig(wake_word="friday"),
    )
    voice_cmd.mode = VoiceMode.WAKE_WORD
    transcript2, response2 = voice_cmd.process_audio_segment(np.ones(400, dtype=np.float32))
    assert response2 is not None
    assert response2.intent == "date"
    assert tts.stopped_count == 1
    assert "Today's date is" in tts.spoken[-1]


def test_audio_device_enumeration_does_not_crash() -> None:
    # Real sounddevice query on laptop (returns list; empty only if headless/unavailable)
    inputs = list_input_devices()
    outputs = list_output_devices()
    assert isinstance(inputs, list)
    assert isinstance(outputs, list)


def test_resample_and_speech_sanitization() -> None:
    from friday.audio import resample_audio, sanitize_speech_text

    src = np.sin(np.linspace(0, 2 * np.pi, 4800, dtype=np.float32))
    out = resample_audio(src, orig_sr=48000, target_sr=16000)
    assert len(out) == 1600
    assert out.dtype == np.float32

    cleaned = sanitize_speech_text("**Battery** is `88%` -> see [link](https://example.com)")
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "88%" in cleaned


def test_voice_subsystem_config_and_graceful_error_recovery(tmp_path: Path) -> None:
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )
    tts = MockTTS()
    vs = VoiceSubsystem(engine=engine, stt=MockSTT("hello"), tts=tts)
    vs.configure(speech_rate=210, volume=0.75, energy_threshold=0.025, speak_replies=False, voice_id="sapi:")
    status = vs.status()
    assert status["speech_rate"] == 210
    assert status["volume"] == 0.75
    assert status["energy_threshold"] == 0.025
    assert status["speak_replies"] is False

    # Unavailable microphone index should fail gracefully without raising
    vs.configure(input_device_index=99999, update_input_device=True)
    ok = vs.start_ptt_recording()
    assert ok is False
    assert vs.last_error is not None

