"""Tests for FRIDAY's Hardware Abstraction Layer (HAL), safety limits, and emergency stop."""

import json

from friday.hardware import (
    DeviceTransport,
    HardwareAbstractionLayer,
    HardwareCommandType,
    HardwareDevice,
    SafetyLimits,
    list_serial_ports,
)


class LoopbackTestTransport(DeviceTransport):
    """In-memory test transport simulating protocol responses for unit testing."""

    def __init__(self, responses: dict[str, dict] | None = None) -> None:
        self._connected = True
        self.sent_lines: list[str] = []
        self._responses = responses or {}

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def send_command(self, line: str, timeout_seconds: float = 3.0) -> str:
        self.sent_lines.append(line)
        cmd = json.loads(line).get("cmd", "")
        if cmd in self._responses:
            return json.dumps(self._responses[cmd])
        return json.dumps({"ok": True, "cmd": cmd})


def test_hal_enforces_allowlist_and_confirmation() -> None:
    hal = HardwareAbstractionLayer()
    transport = LoopbackTestTransport()
    device = HardwareDevice(
        device_id="desk_esp32",
        platform="esp32",
        transport_type="serial",
        endpoint="COM3",
        capabilities=(
            HardwareCommandType.READ_TEMP,
            HardwareCommandType.SET_RELAY,
            HardwareCommandType.SET_SERVO,
        ),
    )
    hal.register_device(device, transport)

    # Unlisted command rejected
    bad_cmd = hal.execute("desk_esp32", "FLASH_RAW_FIRMWARE")
    assert bad_cmd.success is False

    # Actuator without confirmation rejected
    denied = hal.execute("desk_esp32", HardwareCommandType.SET_RELAY, {"channel": 1, "state": "ON"})
    assert denied.success is False
    assert "authorization" in (denied.error or "").lower()

    # Actuator with confirmation succeeds
    hal.set_confirmation_callback(lambda _d, _c, _p: True)
    ok = hal.execute("desk_esp32", HardwareCommandType.SET_RELAY, {"channel": 1, "state": "ON"})
    assert ok.success is True
    assert len(transport.sent_lines) == 1


def test_hal_enforces_safety_limits_and_threshold_checks() -> None:
    hal = HardwareAbstractionLayer(
        limits=SafetyLimits(servo_min_angle=0, servo_max_angle=120, water_ph_min=6.5, water_ph_max=8.5, water_tds_max_ppm=500),
        confirmation_callback=lambda _d, _c, _p: True,
    )
    transport = LoopbackTestTransport(
        responses={
            "READ_WATER_QUALITY": {"ok": True, "ph": 9.2, "tds_ppm": 650},
        }
    )
    device = HardwareDevice(
        device_id="water_node",
        platform="arduino_uno",
        transport_type="serial",
        endpoint="COM4",
        capabilities=(HardwareCommandType.SET_SERVO, HardwareCommandType.READ_WATER_QUALITY),
    )
    hal.register_device(device, transport)

    # Out-of-bounds servo angle blocked before sending to hardware
    servo_err = hal.execute("water_node", HardwareCommandType.SET_SERVO, {"angle": 175})
    assert servo_err.success is False
    assert "safe bounds" in (servo_err.error or "")
    assert len(transport.sent_lines) == 0

    # Water quality threshold breach flagged clearly
    water = hal.execute("water_node", HardwareCommandType.READ_WATER_QUALITY)
    assert water.success is True
    assert water.within_limits is False
    assert len(water.alerts) == 2


def test_hal_emergency_stop_blocks_actuators() -> None:
    hal = HardwareAbstractionLayer(confirmation_callback=lambda _d, _c, _p: True)
    transport = LoopbackTestTransport()
    device = HardwareDevice(
        device_id="uno_1",
        platform="arduino_uno",
        transport_type="serial",
        endpoint="COM5",
        capabilities=(HardwareCommandType.SET_LED, HardwareCommandType.READ_TEMP),
    )
    hal.register_device(device, transport)

    estop_results = hal.emergency_stop()
    assert hal.estop_active is True
    assert estop_results[0].success is True

    # Actuators blocked while ESTOP is active
    blocked = hal.execute("uno_1", HardwareCommandType.SET_LED, {"state": "ON"})
    assert blocked.success is False
    assert "emergency stop" in (blocked.error or "").lower()

    # Read-only sensors still allowed
    sensor = hal.execute("uno_1", HardwareCommandType.READ_TEMP)
    assert sensor.success is True


def test_serial_port_enumeration_returns_list() -> None:
    assert isinstance(list_serial_ports(), list)
