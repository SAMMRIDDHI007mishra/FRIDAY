"""Thread-safe event bus unifying FRIDAY's voice, brain, memory, tools, tasks, vision, and UI."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SystemEvent:
    """Immutable event emitted across FRIDAY subsystems."""

    seq: int
    event_type: str
    source: str
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "event_type": self.event_type,
            "source": self.source,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }


EventHandler = Callable[[SystemEvent], None]


class EventBus:
    """Lightweight in-process pub/sub bus with bounded history for UI streaming and polling."""

    def __init__(self, history_limit: int = 250) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[SystemEvent] = deque(maxlen=history_limit)
        self._subscribers: dict[str, list[EventHandler]] = {}
        self._wildcard_subscribers: list[EventHandler] = []

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Subscribe a callback to a specific event_type (or '*' for all events)."""
        with self._lock:
            if event_type == "*":
                if handler not in self._wildcard_subscribers:
                    self._wildcard_subscribers.append(handler)
            else:
                handlers = self._subscribers.setdefault(event_type, [])
                if handler not in handlers:
                    handlers.append(handler)

    def unsubscribe(self, event_type: str, handler: EventHandler) -> None:
        with self._lock:
            if event_type == "*":
                if handler in self._wildcard_subscribers:
                    self._wildcard_subscribers.remove(handler)
            else:
                handlers = self._subscribers.get(event_type, [])
                if handler in handlers:
                    handlers.remove(handler)

    def publish(self, event_type: str, source: str, payload: dict[str, Any] | None = None) -> SystemEvent:
        """Record an event and invoke subscribers safely outside the lock."""
        with self._lock:
            self._seq += 1
            event = SystemEvent(
                seq=self._seq,
                event_type=event_type,
                source=source,
                payload=dict(payload or {}),
            )
            self._history.append(event)
            targets = list(self._subscribers.get(event_type, ())) + list(self._wildcard_subscribers)

        for handler in targets:
            try:
                handler(event)
            except Exception:  # noqa: BLE001 - isolate subscriber errors
                logger.exception("Event handler failed for '%s'", event_type)
        return event

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    def since(self, seq: int = 0, limit: int = 100) -> list[SystemEvent]:
        """Return events emitted strictly after the given sequence number."""
        with self._lock:
            items = [e for e in self._history if e.seq > seq]
        return items[-limit:] if len(items) > limit else items

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
