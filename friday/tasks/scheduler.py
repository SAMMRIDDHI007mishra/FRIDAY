"""Persistent background reminder scheduler that survives restarts via SQLite polling."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from friday.events import EventBus
from friday.tasks.manager import ReminderRecord, TaskManager, format_local_time

logger = logging.getLogger(__name__)


class ReminderScheduler:
    """Lightweight daemon thread checking SQLite for due reminders (including missed ones after restart)."""

    def __init__(
        self,
        task_manager: TaskManager,
        event_bus: EventBus | None = None,
        on_trigger: Callable[[ReminderRecord], None] | None = None,
        poll_seconds: float = 5.0,
    ) -> None:
        self.task_manager = task_manager
        self.event_bus = event_bus
        self.on_trigger = on_trigger
        self.poll_seconds = max(0.5, float(poll_seconds))
        self._checks: list[Callable[[], None]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def add_check(self, check: Callable[[], None]) -> None:
        """Run an extra quick check on every poll."""
        self._checks.append(check)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def check_once(self) -> list[ReminderRecord]:
        due = self.task_manager.pop_due_reminders()
        for rem in due:
            if self.event_bus is not None:
                self.event_bus.publish(
                    "reminder_triggered",
                    "scheduler",
                    {
                        "id": rem.id,
                        "message": rem.message,
                        "remind_at": rem.remind_at,
                        "local_time": format_local_time(rem.remind_at),
                        "recurrence": rem.recurrence,
                    },
                )
            if self.on_trigger is not None:
                try:
                    self.on_trigger(rem)
                except Exception:  # noqa: BLE001
                    logger.exception("Reminder trigger callback failed for #%d", rem.id)
        return due

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="friday-reminder-scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception:  # noqa: BLE001
                logger.exception("ReminderScheduler poll error")
            for check in self._checks:
                try:
                    check()
                except Exception:  # noqa: BLE001
                    logger.exception("Scheduled check failed")
            self._stop_event.wait(self.poll_seconds)
