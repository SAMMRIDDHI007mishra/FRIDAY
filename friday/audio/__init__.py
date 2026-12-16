"""Real-time audio and voice subsystem for FRIDAY."""

from friday.audio.devices import AudioDeviceInfo, list_input_devices, list_output_devices
from friday.audio.stt import FasterWhisperSTT, STTBackend
from friday.audio.subsystem import VoiceConfig, VoiceMode, VoiceSubsystem
from friday.audio.tts import Pyttsx3TTS, TTSBackend
from friday.audio.vad import EnergyVAD, detect_wake_word

__all__ = [
    "AudioDeviceInfo",
    "EnergyVAD",
    "FasterWhisperSTT",
    "Pyttsx3TTS",
    "STTBackend",
    "TTSBackend",
    "VoiceConfig",
    "VoiceMode",
    "VoiceSubsystem",
    "detect_wake_word",
    "list_input_devices",
    "list_output_devices",
]
