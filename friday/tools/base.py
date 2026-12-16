"""Core tool definitions, permission tiers, and execution result models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class PermissionLevel(str, Enum):
    """Four-tier least-privilege classification for all FRIDAY tools."""

    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    REQUIRES_CONFIRMATION = "requires_confirmation"
    PROHIBITED = "prohibited"


@dataclass(frozen=True)
class ToolResult:
    """Verified outcome of executing a FRIDAY tool."""

    success: bool
    output: str
    verified: bool = False
    error: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass(frozen=True)
class ToolDefinition:
    """Registered capability exposed safely to FRIDAY's agent loop."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    permission: PermissionLevel
    handler: Callable[..., ToolResult]
    verifier: Callable[[ToolResult], bool] | None = None
    timeout_seconds: float = 10.0

    def to_function_declaration(self) -> dict[str, Any]:
        """Export OpenAPI/JSON-Schema declaration compatible with Gemini/Ollama function calling."""
        return {
            "name": self.name,
            "description": f"[{self.permission.value}] {self.description}",
            "parameters": self.parameters_schema,
        }


@dataclass(frozen=True)
class ToolExecutionRecord:
    """Audit log entry recording every tool execution attempt and verification status."""

    timestamp: str
    tool_name: str
    permission: PermissionLevel
    arguments: dict[str, Any]
    approved: bool
    success: bool
    verified: bool
    output_preview: str
    error: str | None = None
    duration_ms: float = 0.0

    @classmethod
    def create(
        cls,
        tool_name: str,
        permission: PermissionLevel,
        arguments: dict[str, Any],
        approved: bool,
        result: ToolResult,
    ) -> ToolExecutionRecord:
        preview = result.output[:200] if result.output else ""
        return cls(
            timestamp=datetime.now(timezone.utc).isoformat(),
            tool_name=tool_name,
            permission=permission,
            arguments=dict(arguments),
            approved=approved,
            success=result.success,
            verified=result.verified,
            output_preview=preview,
            error=result.error,
            duration_ms=result.duration_ms,
        )
