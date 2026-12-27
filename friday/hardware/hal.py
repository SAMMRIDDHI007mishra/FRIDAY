"""Hardware Abstraction Layer (HAL) with allowlists, safety bounds, and emergency stop."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from friday.hardware.models import (
    ACTUATOR_COMMANDS,
    HardwareCommandType,
    HardwareDevice,
    HardwareResponse,
    SafetyLimits,
)
from friday.hardware.transports import DeviceTransport

logger = logging.getLogger(__name__)

HardwareConfirmationCallback = Callable[[HardwareDevice, HardwareCommandType, dict[str, Any]], bool]


class HardwareAbstractionLayer:
    """Safely mediates all communication between FRIDAY and physical microcontrollers."""

    def __init__(
        self,
        limits: SafetyLimits | None = None,
        confirmation_callback: HardwareConfirmationCallback | None = None,
    ) -> None:
        self.limits = limits or SafetyLimits()
        self._confirmation_callback = confirmation_callback
        self._devices: dict[str, tuple[HardwareDevice, DeviceTransport]] = {}
        self.estop_active: bool = False

    def set_confirmation_callback(self, callback: HardwareConfirmationCallback | None) -> None:
        self._confirmation_callback = callback

    def register_device(self, device: HardwareDevice, transport: DeviceTransport) -> None:
        """Register a physical device and its transport link."""
        self._devices[device.device_id] = (device, transport)

    def list_devices(self) -> list[dict[str, Any]]:
        """List registered devices and live connection status."""
        output: list[dict[str, Any]] = []
        for dev, transport in list(self._devices.values()):
            output.append(
                {
                    "device_id": dev.device_id,
                    "platform": dev.platform,
                    "transport": dev.transport_type,
                    "endpoint": dev.endpoint,
                    "connected": transport.is_connected(),
                    "capabilities": [c.value for c in dev.capabilities],
                }
            )
        return output

    def emergency_stop(self) -> list[HardwareResponse]:
        """Engage emergency stop immediately, blocking actuators and notifying connected devices."""
        self.estop_active = True
        results: list[HardwareResponse] = []
        for dev, transport in list(self._devices.values()):
            if not transport.is_connected():
                results.append(
                    HardwareResponse(
                        success=True,
                        device_id=dev.device_id,
                        command=HardwareCommandType.ESTOP.value,
                        raw_reply="OFFLINE_ESTOP_LATCHED",
                    )
                )
                continue
            try:
                reply = transport.send_command(json.dumps({"cmd": HardwareCommandType.ESTOP.value}))
                results.append(
                    HardwareResponse(
                        success=True,
                        device_id=dev.device_id,
                        command=HardwareCommandType.ESTOP.value,
                        raw_reply=reply,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    HardwareResponse(
                        success=False,
                        device_id=dev.device_id,
                        command=HardwareCommandType.ESTOP.value,
                        error=str(exc),
                    )
                )
        return results

    def unregister_device(self, device_id: str) -> bool:
        """Disconnect and forget a device. Returns False if it was not registered."""
        entry = self._devices.pop(device_id, None)
        if entry is None:
            return False
        entry[1].disconnect()
        return True

    def clear_emergency_stop(self) -> None:
        """Explicitly release the emergency stop latch."""
        self.estop_active = False

    def _validate_safety_limits(
        self,
        command: HardwareCommandType,
        params: dict[str, Any],
    ) -> str | None:
        if command == HardwareCommandType.SET_SERVO:
            angle = params.get("angle")
            if not isinstance(angle, (int, float)):
                return "SET_SERVO requires numeric 'angle'."
            if not (self.limits.servo_min_angle <= angle <= self.limits.servo_max_angle):
                return (
                    f"Servo angle {angle} is outside safe bounds "
                    f"[{self.limits.servo_min_angle}, {self.limits.servo_max_angle}]."
                )

        if command == HardwareCommandType.SET_RELAY:
            channel = params.get("channel")
            state = params.get("state")
            if channel not in self.limits.allowed_relay_channels:
                return f"Relay channel {channel} is not in allowed channels {self.limits.allowed_relay_channels}."
            if state not in ("ON", "OFF", True, False, 0, 1):
                return "SET_RELAY requires 'state' of ON/OFF or boolean."

        if command == HardwareCommandType.SET_LED:
            state = params.get("state")
            if state not in ("ON", "OFF", True, False, 0, 1):
                return "SET_LED requires 'state' of ON/OFF or boolean."

        return None

    def _evaluate_sensor_thresholds(
        self,
        command: HardwareCommandType,
        parsed: dict[str, Any],
    ) -> tuple[bool | None, tuple[str, ...]]:
        alerts: list[str] = []

        if command == HardwareCommandType.READ_TEMP and "temp_c" in parsed:
            temp = float(parsed["temp_c"])
            if temp < self.limits.temp_min_c or temp > self.limits.temp_max_c:
                alerts.append(
                    f"Temperature {temp:.1f}C outside configured range "
                    f"[{self.limits.temp_min_c}, {self.limits.temp_max_c}]C."
                )
            return len(alerts) == 0, tuple(alerts)

        if command == HardwareCommandType.READ_WATER_QUALITY:
            checked = False
            if "ph" in parsed:
                checked = True
                ph = float(parsed["ph"])
                if ph < self.limits.water_ph_min or ph > self.limits.water_ph_max:
                    alerts.append(
                        f"Water pH {ph:.2f} outside safe range "
                        f"[{self.limits.water_ph_min}, {self.limits.water_ph_max}]."
                    )
            if "tds_ppm" in parsed:
                checked = True
                tds = float(parsed["tds_ppm"])
                if tds > self.limits.water_tds_max_ppm:
                    alerts.append(
                        f"Water TDS {tds:.0f} ppm exceeds limit {self.limits.water_tds_max_ppm:.0f} ppm."
                    )
            return (len(alerts) == 0 if checked else None), tuple(alerts)

        return None, ()

    def execute(
        self,
        device_id: str,
        command: HardwareCommandType | str,
        params: dict[str, Any] | None = None,
        pre_approved: bool = False,
    ) -> HardwareResponse:
        """Validate allowlist, safety bounds, confirmation, send to device, and verify reply."""
        try:
            cmd_enum = command if isinstance(command, HardwareCommandType) else HardwareCommandType(str(command))
        except ValueError:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=str(command),
                error=f"Command '{command}' is not on the hardware allowlist.",
            )

        entry = self._devices.get(device_id)
        if entry is None:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error=f"Hardware device '{device_id}' is not registered.",
            )

        device, transport = entry
        clean_params = params or {}

        if self.estop_active and cmd_enum in ACTUATOR_COMMANDS:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error="Emergency Stop is active. Actuator commands are blocked until cleared.",
            )

        if device.capabilities and cmd_enum not in device.capabilities and cmd_enum != HardwareCommandType.ESTOP:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error=f"Device '{device_id}' does not declare capability '{cmd_enum.value}'.",
            )

        safety_err = self._validate_safety_limits(cmd_enum, clean_params)
        if safety_err:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error=safety_err,
            )

        if cmd_enum in ACTUATOR_COMMANDS and not pre_approved:
            if self._confirmation_callback is None or not self._confirmation_callback(
                device, cmd_enum, clean_params
            ):
                return HardwareResponse(
                    success=False,
                    device_id=device_id,
                    command=cmd_enum.value,
                    error=f"Physical action '{cmd_enum.value}' requires explicit user authorization.",
                )

        if not transport.is_connected():
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error=f"Device '{device_id}' is offline/disconnected.",
            )

        wire_payload = json.dumps({"cmd": cmd_enum.value, "params": clean_params}, separators=(",", ":"))
        try:
            raw_reply = transport.send_command(wire_payload)
        except Exception as exc:  # noqa: BLE001
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                error=f"Transport failure: {exc}",
            )

        parsed_data: dict[str, Any] = {}
        try:
            maybe_json = json.loads(raw_reply)
            if isinstance(maybe_json, dict):
                parsed_data = maybe_json
        except ValueError:
            parsed_data = {"raw": raw_reply}

        if parsed_data.get("ok") is False:
            return HardwareResponse(
                success=False,
                device_id=device_id,
                command=cmd_enum.value,
                raw_reply=raw_reply,
                data=parsed_data,
                error=str(parsed_data.get("error", "Device reported command failure.")),
            )

        within_limits, alerts = self._evaluate_sensor_thresholds(cmd_enum, parsed_data)
        return HardwareResponse(
            success=bool(raw_reply),
            device_id=device_id,
            command=cmd_enum.value,
            raw_reply=raw_reply,
            data=parsed_data,
            within_limits=within_limits,
            alerts=alerts,
            error=None if raw_reply else "Device returned an empty response.",
        )
