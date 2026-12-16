"""Shared data models for FRIDAY's command and response lifecycle."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineResponse:
    """Structured result returned by FridayEngine for any input channel (CLI, Voice, Web UI)."""

    text: str
    intent: str
    should_exit: bool = False
    provider: str = "rules"
    model: str = ""
    tools_used: tuple[str, ...] = ()
    error: str | None = None
