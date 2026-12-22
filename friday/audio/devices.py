"""Audio input/output device discovery, rate negotiation, and resampling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import gcd

import numpy as np

logger = logging.getLogger(__name__)

_PREFERRED_HOSTAPIS = ("windows wasapi", "mme", "windows directsound")


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available microphone or speaker endpoint."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    hostapi: str = ""
    is_default: bool = False


def _query_all_devices() -> tuple[list[AudioDeviceInfo], int | None, int | None]:
    try:
        import sounddevice as sd

        raw = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in, default_out = sd.default.device
    except Exception:  # noqa: BLE001
        return [], None, None

    devices: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw):
        host_idx = int(dev.get("hostapi", 0))
        host_name = ""
        if 0 <= host_idx < len(hostapis):
            host_name = str(hostapis[host_idx].get("name", ""))
        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                max_input_channels=int(dev.get("max_input_channels", 0)),
                max_output_channels=int(dev.get("max_output_channels", 0)),
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                hostapi=host_name,
                is_default=(idx == default_in or idx == default_out),
            )
        )
    return devices, default_in, default_out


def _filter_usable_devices(devices: list[AudioDeviceInfo], is_input: bool) -> list[AudioDeviceInfo]:
    """Prefer MME/WASAPI/DirectSound endpoints and hide virtual loopback/WDM-KS noise when usable endpoints exist."""
    preferred = [
        d
        for d in devices
        if d.hostapi.lower() in _PREFERRED_HOSTAPIS
        and not (is_input and "stereo mix" in d.name.lower())
        and not (is_input and "pc speaker" in d.name.lower())
    ]
    return preferred if preferred else devices


def list_input_devices(include_all_hostapis: bool = False) -> list[AudioDeviceInfo]:
    """Return available audio input (microphone) devices."""
    devices, default_in, _ = _query_all_devices()
    inputs = [
        AudioDeviceInfo(
            index=d.index,
            name=d.name,
            max_input_channels=d.max_input_channels,
            max_output_channels=d.max_output_channels,
            default_samplerate=d.default_samplerate,
            hostapi=d.hostapi,
            is_default=(d.index == default_in),
        )
        for d in devices
        if d.max_input_channels > 0
    ]
    return inputs if include_all_hostapis else _filter_usable_devices(inputs, is_input=True)


def list_output_devices(include_all_hostapis: bool = False) -> list[AudioDeviceInfo]:
    """Return available audio output (speaker/headphone) devices."""
    devices, _, default_out = _query_all_devices()
    outputs = [
        AudioDeviceInfo(
            index=d.index,
            name=d.name,
            max_input_channels=d.max_input_channels,
            max_output_channels=d.max_output_channels,
            default_samplerate=d.default_samplerate,
            hostapi=d.hostapi,
            is_default=(d.index == default_out),
        )
        for d in devices
        if d.max_output_channels > 0
    ]
    return outputs if include_all_hostapis else _filter_usable_devices(outputs, is_input=False)


def select_capture_samplerate(device_index: int | None, preferred_sr: int = 16000) -> int:
    """Negotiate a supported sample rate for the chosen microphone."""
    try:
        import sounddevice as sd

        dev = sd.query_devices(device=device_index, kind="input")
        default_sr = int(round(float(dev.get("default_samplerate", preferred_sr))))
        # Prefer device native sample rate first (scipy resample_poly downsamples cleanly vs MME driver)
        candidates = [default_sr, 48000, 44100, preferred_sr, 16000]
        seen: set[int] = set()
        for sr in candidates:
            if sr in seen or sr <= 0:
                continue
            seen.add(sr)
            try:
                sd.check_input_settings(device=device_index, channels=1, dtype="float32", samplerate=sr)
                return sr
            except Exception:  # noqa: BLE001
                continue
        return default_sr or preferred_sr
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not query input samplerate for device %s: %s", device_index, exc)
        return preferred_sr


def select_output_samplerate(device_index: int | None, preferred_sr: int = 48000) -> int:
    """Negotiate a native, glitch-free output sample rate for the chosen speaker endpoint."""
    try:
        import sounddevice as sd

        dev = sd.query_devices(device=device_index, kind="output")
        default_sr = int(round(float(dev.get("default_samplerate", preferred_sr))))
        candidates = [default_sr, preferred_sr, 48000, 44100, 24000, 22050]
        seen: set[int] = set()
        for sr in candidates:
            if sr in seen or sr <= 0:
                continue
            seen.add(sr)
            try:
                sd.check_output_settings(device=device_index, channels=1, dtype="float32", samplerate=sr)
                return sr
            except Exception:  # noqa: BLE001
                continue
        return default_sr or preferred_sr
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not query output samplerate for device %s: %s", device_index, exc)
        return preferred_sr


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample mono float32 audio cleanly to target_sr."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or orig_sr <= 0 or orig_sr == target_sr:
        return arr

    try:
        from scipy.signal import resample_poly

        divisor = gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // divisor
        down = int(orig_sr) // divisor
        return resample_poly(arr, up, down).astype(np.float32, copy=False)
    except Exception:  # noqa: BLE001
        new_len = max(1, int(round(len(arr) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)
