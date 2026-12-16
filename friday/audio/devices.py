"""Audio input/output device discovery using sounddevice."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available microphone or speaker endpoint."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


def _query_all_devices() -> list[AudioDeviceInfo]:
    try:
        import sounddevice as sd

        raw = sd.query_devices()
    except Exception:  # noqa: BLE001
        return []

    devices: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw):
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
            )
        )
    return devices


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return available audio input (microphone) devices."""
    return [d for d in _query_all_devices() if d.max_input_channels > 0]


def list_output_devices() -> list[AudioDeviceInfo]:
    """Return available audio output (speaker/headphone) devices."""
    return [d for d in _query_all_devices() if d.max_output_channels > 0]
