"""Physical communication transports (USB Serial and MQTT) for Arduino and ESP32."""

from __future__ import annotations

import logging
import queue
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SerialPortInfo:
    """Describes a detected USB serial port."""

    device: str
    description: str
    hwid: str


def list_serial_ports() -> list[SerialPortInfo]:
    """Enumerate available USB/COM serial ports using pyserial."""
    try:
        from serial.tools import list_ports

        return [
            SerialPortInfo(
                device=str(port.device),
                description=str(port.description),
                hwid=str(port.hwid),
            )
            for port in list_ports.comports()
        ]
    except Exception:  # noqa: BLE001
        return []


class DeviceTransport(ABC):
    """Abstract bidirectional link to a microcontroller."""

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the device."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close connection cleanly."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if transport is currently connected."""

    @abstractmethod
    def send_command(self, line: str, timeout_seconds: float = 3.0) -> str:
        """Send a line-delimited command and return the device's verified reply."""


class SerialTransport(DeviceTransport):
    """USB Serial transport for Arduino Uno / ESP32 (JSON or line protocol)."""

    def __init__(self, port: str, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate
        self._serial = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        import serial

        self._serial = serial.Serial(self.port, baudrate=self.baudrate, timeout=2.0)

    def disconnect(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None

    def is_connected(self) -> bool:
        return bool(self._serial is not None and getattr(self._serial, "is_open", False))

    def send_command(self, line: str, timeout_seconds: float = 3.0) -> str:
        if not self.is_connected():
            raise ConnectionError(f"Serial port '{self.port}' is not connected.")
        assert self._serial is not None
        payload = (line.strip() + "\n").encode("utf-8")
        with self._lock:  # Keep each request paired with its own reply across threads.
            self._serial.timeout = timeout_seconds
            self._serial.write(payload)
            self._serial.flush()
            raw = self._serial.readline()
        return raw.decode("utf-8", errors="replace").strip()


class MqttTransport(DeviceTransport):
    """Wi-Fi MQTT transport for ESP32 / IoT sensor nodes."""

    def __init__(
        self,
        broker_host: str,
        broker_port: int = 1883,
        command_topic: str = "friday/devices/cmd",
        response_topic: str = "friday/devices/resp",
    ) -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.command_topic = command_topic
        self.response_topic = response_topic
        self._client = None
        self._connected = False
        self._responses: queue.Queue[str] = queue.Queue()

    def connect(self) -> None:
        import paho.mqtt.client as mqtt

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def _on_connect(_client, _userdata, _flags, reason_code, _properties=None) -> None:
            self._connected = reason_code == 0
            if self._connected:
                client.subscribe(self.response_topic)

        def _on_message(_client, _userdata, msg) -> None:
            self._responses.put(msg.payload.decode("utf-8", errors="replace").strip())

        client.on_connect = _on_connect
        client.on_message = _on_message
        client.connect(self.broker_host, self.broker_port, keepalive=30)
        client.loop_start()
        self._client = client
        self._connected = True

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            finally:
                self._client = None
                self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    def send_command(self, line: str, timeout_seconds: float = 3.0) -> str:
        if not self.is_connected():
            raise ConnectionError(f"MQTT broker '{self.broker_host}' is not connected.")
        assert self._client is not None
        # Drain stale responses before issuing command
        while not self._responses.empty():
            try:
                self._responses.get_nowait()
            except queue.Empty:
                break

        self._client.publish(self.command_topic, line.strip(), qos=1)
        try:
            return self._responses.get(timeout=timeout_seconds)
        except queue.Empty as exc:
            raise TimeoutError(f"No MQTT reply within {timeout_seconds:.1f}s.") from exc
