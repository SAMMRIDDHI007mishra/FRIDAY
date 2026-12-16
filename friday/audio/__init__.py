"""Real-time audio and voice subsystem for FRIDAY."""

from friday.audio.devices import (
    AudioDeviceInfo,
    list_input_devices,
    list_output_devices,
    resample_audio,
    select_capture_samplerate,
)
from friday.audio.stt import (
    AutoSTT,
    FasterWhisperSTT,
    OnnxWhisperSTT,
    STTBackend,
    WindowsSpeechSTT,
)
from friday.audio.subsystem import VoiceConfig, VoiceMode, VoiceState, VoiceSubsystem
from friday.audio.tts import Pyttsx3TTS, TTSBackend, UnifiedWindowsTTS, sanitize_speech_text
from friday.audio.vad import EnergyVAD, detect_wake_word

__all__ = [
    "AudioDeviceInfo",
    "AutoSTT",
    "EnergyVAD",
    "FasterWhisperSTT",
    "OnnxWhisperSTT",
    "Pyttsx3TTS",
    "STTBackend",
    "TTSBackend",
    "UnifiedWindowsTTS",
    "VoiceConfig",
    "VoiceMode",
    "VoiceState",
    "VoiceSubsystem",
    "WindowsSpeechSTT",
    "detect_wake_word",
    "list_input_devices",
    "list_output_devices",
    "resample_audio",
    "sanitize_speech_text",
    "select_capture_samplerate",
]
