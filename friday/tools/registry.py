"""Permissioned tool registry with allowlist, timeouts, confirmation, and audit history."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from friday.events import EventBus
from friday.tools.base import (
    PermissionLevel,
    ToolDefinition,
    ToolExecutionRecord,
    ToolResult,
)

logger = logging.getLogger(__name__)

ConfirmationCallback = Callable[[ToolDefinition, dict[str, Any]], bool]


class _ToolTimeout(Exception):
    """Internal marker: distinct from TimeoutErrors raised by a tool's own network calls."""


def _run_with_timeout(handler: Callable[..., ToolResult], args: dict[str, Any], timeout: float) -> ToolResult:
    """Run a handler on a daemon thread so a hung tool can never block the caller or process exit."""
    outcome: dict[str, Any] = {}

    def _target() -> None:
        try:
            outcome["result"] = handler(**args)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            outcome["error"] = exc

    worker = threading.Thread(target=_target, name="friday-tool", daemon=True)
    worker.start()
    worker.join(timeout)
    if "error" in outcome:
        raise outcome["error"]
    if "result" not in outcome:
        raise _ToolTimeout
    return outcome["result"]


class ToolRegistry:
    """Central allowlist registry enforcing permissions, timeouts, and verification."""

    def __init__(
        self,
        confirmation_callback: ConfirmationCallback | None = None,
        history_limit: int = 100,
        event_bus: EventBus | None = None,
    ) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._confirmation_callback = confirmation_callback
        self._history: deque[ToolExecutionRecord] = deque(maxlen=history_limit)
        self.event_bus = event_bus

    def set_confirmation_callback(self, callback: ConfirmationCallback | None) -> None:
        """Set or replace the interactive/UI confirmation callback."""
        self._confirmation_callback = callback

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool on the explicit allowlist."""
        if not tool.name or not tool.name.strip():
            raise ValueError("Tool name cannot be empty.")
        if tool.permission == PermissionLevel.PROHIBITED:
            raise ValueError(f"Cannot register prohibited tool '{tool.name}'.")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry."""
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> ToolDefinition | None:
        """Return a registered tool definition or None if not allowlisted."""
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tools."""
        return list(self._tools.values())

    def export_declarations(self) -> list[dict[str, Any]]:
        """Export tool schemas for LLM function calling."""
        return [tool.to_function_declaration() for tool in self._tools.values()]

    def history(self) -> list[ToolExecutionRecord]:
        """Return recent tool execution audit records (newest last)."""
        return list(self._history)

    def _validate_arguments(self, tool: ToolDefinition, arguments: dict[str, Any]) -> str | None:
        schema = tool.parameters_schema or {}
        required = schema.get("required") or []
        properties = schema.get("properties") or {}

        if not isinstance(arguments, dict):
            return "Tool arguments must be a dictionary."

        for req_key in required:
            if req_key not in arguments or arguments[req_key] is None:
                return f"Missing required parameter '{req_key}' for tool '{tool.name}'."

        for key in arguments:
            if properties and key not in properties:
                return f"Unexpected parameter '{key}' for tool '{tool.name}'."

        return None

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        pre_approved: bool = False,
    ) -> ToolResult:
        """Validate permissions, execute with timeout, verify result, and record audit entry."""
        args = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            result = ToolResult(
                success=False,
                output="",
                verified=False,
                error=f"Tool '{name}' is not on the allowlist.",
            )
            self._history.append(
                ToolExecutionRecord.create(
                    tool_name=name,
                    permission=PermissionLevel.PROHIBITED,
                    arguments=args,
                    approved=False,
                    result=result,
                )
            )
            return result

        if tool.permission == PermissionLevel.PROHIBITED:
            result = ToolResult(
                success=False,
                output="",
                verified=False,
                error=f"Tool '{name}' is prohibited.",
            )
            self._history.append(
                ToolExecutionRecord.create(tool.name, tool.permission, args, False, result)
            )
            return result

        validation_err = self._validate_arguments(tool, args)
        if validation_err:
            result = ToolResult(
                success=False,
                output="",
                verified=False,
                error=validation_err,
            )
            self._history.append(
                ToolExecutionRecord.create(tool.name, tool.permission, args, False, result)
            )
            return result

        if tool.permission == PermissionLevel.REQUIRES_CONFIRMATION and not pre_approved:
            if self._confirmation_callback is None:
                result = ToolResult(
                    success=False,
                    output="",
                    verified=False,
                    error=(
                        f"Tool '{tool.name}' requires explicit user confirmation, "
                        "but no confirmation handler is available."
                    ),
                    data={"requires_confirmation": True, "tool": tool.name, "arguments": args},
                )
                self._history.append(
                    ToolExecutionRecord.create(tool.name, tool.permission, args, False, result)
                )
                return result

            if not self._confirmation_callback(tool, args):
                result = ToolResult(
                    success=False,
                    output="Action cancelled by user.",
                    verified=True,
                    error="User declined confirmation.",
                    data={"cancelled": True},
                )
                self._history.append(
                    ToolExecutionRecord.create(tool.name, tool.permission, args, False, result)
                )
                return result

        start = time.perf_counter()
        if self.event_bus is not None:
            self.event_bus.publish(
                "tool_requested",
                "tools",
                {"tool": tool.name, "permission": tool.permission.value, "arguments": dict(args)},
            )
        try:
            result = _run_with_timeout(tool.handler, args, tool.timeout_seconds)
        except _ToolTimeout:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            result = ToolResult(
                success=False,
                output="",
                verified=False,
                error=f"Tool '{tool.name}' timed out after {tool.timeout_seconds:.1f}s (it may still be finishing in the background).",
                duration_ms=elapsed_ms,
            )
            return self._finish(tool, args, result)
        except Exception as exc:  # noqa: BLE001 - isolate tool crashes from core engine
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.exception("Tool '%s' raised an exception", tool.name)
            result = ToolResult(
                success=False,
                output="",
                verified=False,
                error=f"Tool '{tool.name}' failed: {exc}",
                duration_ms=elapsed_ms,
            )
            return self._finish(tool, args, result)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        verified = result.verified
        if result.success and tool.verifier is not None:
            verified = bool(tool.verifier(result))
        elif result.success and not result.verified:
            verified = bool(result.output or result.data)

        final_result = ToolResult(
            success=result.success and verified,
            output=result.output,
            verified=verified,
            error=result.error if result.success and verified else (result.error or "Result verification failed."),
            data=result.data,
            duration_ms=round(elapsed_ms, 2),
        )
        return self._finish(tool, args, final_result)

    def _finish(self, tool: ToolDefinition, args: dict[str, Any], final_result: ToolResult) -> ToolResult:
        """Record the audit entry and announce completion for every executed tool, including failures."""
        self._history.append(
            ToolExecutionRecord.create(tool.name, tool.permission, args, True, final_result)
        )
        if self.event_bus is not None:
            self.event_bus.publish(
                "tool_completed",
                "tools",
                {
                    "tool": tool.name,
                    "permission": tool.permission.value,
                    "success": final_result.success,
                    "verified": final_result.verified,
                    "duration_ms": final_result.duration_ms,
                    "error": final_result.error,
                },
            )
        return final_result
