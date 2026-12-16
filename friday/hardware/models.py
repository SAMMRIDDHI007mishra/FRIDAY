"""Hardware models, allowlisted commands, and safety threshold definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class HardwareCommandType(str, Enum):
    """Explicit allowlist of hardware operations."""

    PING = "PING"
    READ_TEMP = "READ_TEMP"
    READ_HUMIDITY = "READ_HUMIDITY"
    READ_MOTION = "READ_MOTION"
    READ_ULTRASONIC = "READ_ULTRASONIC"
    READ_WATER_QUALITY = "READ_WATER_QUALITY"
    SET_LED = "SET_LED"
    SET_RELAY = "SET_RELAY"
    SET_SERVO = "SET_SERVO"
    ESTOP = "ESTOP"


READ_ONLY_HARDWARE_COMMANDS: frozenset[HardwareCommandType] = frozenset(
    {
        HardwareCommandType.PING,
        HardwareCommandType.READ_TEMP,
        HardwareCommandType.READ_HUMIDITY,
        HardwareCommandType.READ_MOTION,
        HardwareCommandType.READ_ULTRASONIC,
        HardwareCommandType.READ_WATER_QUALITY,
    }
)

ACTUATOR_COMMANDS: frozenset[HardwareCommandType] = frozenset(
    {
        HardwareCommandType.SET_LED,
        HardwareCommandType.SET_RELAY,
        HardwareCommandType.SET_SERVO,
    }
)


@dataclass(frozen=True)
class SafetyLimits:
    """Configurable electrical, mechanical, and environmental safety thresholds."""

    servo_min_angle: int = 0
    servo_max_angle: int = 180
    temp_min_c: float = 0.0
    temp_max_c: float = 45.0
    water_ph_min: float = 6.5
    water_ph_max: float = 8.5
    water_tds_max_ppm: float = 500.0
    allowed_relay_channels: tuple[int, ...] = (1, 2, 3, 4)


@dataclass(frozen=True)
class HardwareDevice:
    """Registered physical microcontroller node."""

    device_id: str
    platform: str  # e.g., 'arduino_uno', 'esp32'
    transport_type: str  # 'serial' or 'mqtt'
    endpoint: str  # e.g., 'COM3' or 'friday/esp32/desk'
    capabilities: tuple[HardwareCommandType, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HardwareResponse:
    """Verified response from a physical hardware node."""

    success: bool
    device_id: str
    command: str
    raw_reply: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    within_limits: bool | None = None
    alerts: tuple[str, ...] = field(default_factory=tuple)
    error: str | None = None
