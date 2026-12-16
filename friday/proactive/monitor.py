"""Opt-in, transparent proactive monitoring for FRIDAY."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import psutil

from friday.hardware.hal import HardwareAbstractionLayer
from friday.memory.store import MemoryStore
from friday.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ProactiveAlert:
    """Single actionable proactive notification generated when opted-in rules trigger."""

    rule: str
    severity: str  # 'info', 'warning', 'critical'
    message: str
    timestamp: str


class ProactiveMonitor:
    """Checks opt-in health/task/hardware rules without silent background surveillance."""

    def __init__(
        self,
        store: MemoryStore,
        registry: ToolRegistry,
        hal: HardwareAbstractionLayer | None = None,
        enabled: bool = False,
        low_battery_threshold: int = 20,
    ) -> None:
        self.store = store
        self.registry = registry
        self.hal = hal
        # Strictly opt-in by default
        self.enabled = enabled
        self.low_battery_threshold = low_battery_threshold
        self.rules_enabled: dict[str, bool] = {
            "battery_low": True,
            "pending_tasks": True,
            "tool_failures": True,
            "hardware_estop": True,
        }

    def set_enabled(self, enabled: bool) -> None:
        """Globally enable or disable proactive checks."""
        self.enabled = bool(enabled)

    def set_rule(self, rule_name: str, enabled: bool) -> None:
        if rule_name in self.rules_enabled:
            self.rules_enabled[rule_name] = bool(enabled)

    def status(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "low_battery_threshold": self.low_battery_threshold,
            "rules": dict(self.rules_enabled),
        }

    def evaluate_once(self) -> list[ProactiveAlert]:
        """Run one pass of enabled proactive checks; returns [] when disabled."""
        if not self.enabled:
            return []

        now = datetime.now(timezone.utc).isoformat()
        alerts: list[ProactiveAlert] = []

        if self.rules_enabled.get("battery_low", False):
            battery = psutil.sensors_battery()
            if battery is not None and not battery.power_plugged and battery.percent <= self.low_battery_threshold:
                alerts.append(
                    ProactiveAlert(
                        rule="battery_low",
                        severity="warning",
                        message=f"Laptop battery is at {battery.percent:.0f}% and not plugged in.",
                        timestamp=now,
                    )
                )

        if self.rules_enabled.get("pending_tasks", False):
            tasks = self.store.list_all(category="tasks", limit=5)
            if tasks:
                alerts.append(
                    ProactiveAlert(
                        rule="pending_tasks",
                        severity="info",
                        message=f"You have {len(tasks)} active task(s) saved in memory (latest: '{tasks[0].key}').",
                        timestamp=now,
                    )
                )

        if self.rules_enabled.get("tool_failures", False):
            recent = self.registry.history()[-5:]
            failed = [rec for rec in recent if rec.approved and not rec.success]
            if failed:
                alerts.append(
                    ProactiveAlert(
                        rule="tool_failures",
                        severity="warning",
                        message=f"Recent tool '{failed[-1].tool_name}' failed: {failed[-1].error or 'unknown error'}.",
                        timestamp=now,
                    )
                )

        if self.rules_enabled.get("hardware_estop", False) and self.hal is not None and self.hal.estop_active:
            alerts.append(
                ProactiveAlert(
                    rule="hardware_estop",
                    severity="critical",
                    message="Hardware Emergency Stop (ESTOP) is currently latched.",
                    timestamp=now,
                )
            )

        return alerts
