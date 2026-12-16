"""Data structures for FRIDAY's core engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EngineResponse:
    """Structured output returned by FridayEngine for any input interface."""

    text: str
    intent: str
    should_exit: bool = False
    provider: str = "rules"
    tools_used: tuple[str, ...] = field(default_factory=tuple)
