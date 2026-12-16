"""Builds and registers FRIDAY's built-in toolset onto a ToolRegistry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from commands.date_commands import get_date
from commands.time_commands import get_time
from friday.hardware.models import ACTUATOR_COMMANDS, READ_ONLY_HARDWARE_COMMANDS, HardwareCommandType
from friday.hardware.transports import list_serial_ports
from friday.memory.store import MEMORY_CATEGORIES, MemoryStore, is_potentially_sensitive
from friday.tools.base import PermissionLevel, ToolDefinition, ToolResult
from friday.tools.os_tools import (
    create_directory,
    fetch_webpage_summary,
    get_running_processes,
    get_system_status,
    list_permitted_files,
    open_approved_app,
    open_permitted_folder,
    organize_move_file,
    read_pdf_file,
    read_text_file,
    safe_calculate,
    search_permitted_files,
    web_search,
    write_text_file,
)
from friday.tools.registry import ConfirmationCallback, ToolRegistry
from memory import MEMORY_FILE

if TYPE_CHECKING:
    from friday.hardware.hal import HardwareAbstractionLayer
    from friday.vision.subsystem import VisionSubsystem


def build_default_registry(
    memory_path: Path = MEMORY_FILE,
    memory_store: MemoryStore | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    confirmation_callback: ConfirmationCallback | None = None,
    vision: VisionSubsystem | None = None,
    hal: HardwareAbstractionLayer | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with safe read-only, memory, vision, hardware, and confirmation-gated tools."""
    roots = allowed_roots or (Path.cwd(),)
    store = memory_store or MemoryStore(
        db_path=memory_path.with_suffix(".db"),
        legacy_json_path=memory_path,
    )
    registry = ToolRegistry(confirmation_callback=confirmation_callback)

    def _tool_time() -> ToolResult:
        now = get_time()
        return ToolResult(success=True, verified=bool(now), output=now, data={"time": now})

    def _tool_date() -> ToolResult:
        today = get_date()
        return ToolResult(success=True, verified=bool(today), output=today, data={"date": today})

    def _tool_remember(key: str, value: str, category: str = "general", confirm_sensitive: bool = False) -> ToolResult:
        if is_potentially_sensitive(key, value) and not confirm_sensitive:
            return ToolResult(
                success=False,
                verified=False,
                output="",
                error=(
                    f"'{key}' appears to contain sensitive data. Ask the user for explicit "
                    "confirmation before storing sensitive memories."
                ),
            )
        try:
            rec = store.upsert(
                key=key,
                value=value,
                category=category,
                allow_sensitive=confirm_sensitive,
            )
        except (ValueError, PermissionError) as exc:
            return ToolResult(success=False, verified=False, output="", error=str(exc))

        verified_rec = store.get(rec.key)
        verified = verified_rec is not None and verified_rec.value == rec.value
        return ToolResult(
            success=verified,
            verified=verified,
            output=f"Remembered [{rec.category}] '{rec.key}' = '{rec.value}'." if verified else "",
            error=None if verified else "Memory write verification failed.",
        )

    def _tool_recall(key: str) -> ToolResult:
        rec = store.get(key)
        if rec is None:
            return ToolResult(success=True, verified=True, output=f"No memory found for '{key}'.")
        return ToolResult(success=True, verified=True, output=f"[{rec.category}] {rec.key}: {rec.value}")

    def _tool_search_memories(query: str, limit: int = 10) -> ToolResult:
        matches = store.search(query, limit=max(1, min(limit, 25)))
        if not matches:
            return ToolResult(success=True, verified=True, output=f"No memories matching '{query}'.")
        lines = [f"- [{m.category}] {m.key}: {m.value}" for m in matches]
        return ToolResult(
            success=True,
            verified=True,
            output="\n".join(lines),
            data={"count": len(matches)},
        )

    def _tool_forget(key: str) -> ToolResult:
        removed = store.delete(key)
        msg = f"Forgot '{key}'." if removed else f"No memory named '{key}' existed."
        return ToolResult(success=True, verified=True, output=msg, data={"removed": removed})

    def _tool_list_memories(category: str = "") -> ToolResult:
        records = store.list_all(category=category or None, limit=30)
        if not records:
            return ToolResult(success=True, verified=True, output="No stored memories yet.")
        lines = [f"- [{m.category}] {m.key}: {m.value}" for m in records]
        return ToolResult(success=True, verified=True, output="\n".join(lines), data={"count": len(records)})

    def _tool_describe_camera() -> ToolResult:
        if vision is None:
            return ToolResult(success=False, output="", error="Vision subsystem is not attached.")
        if not vision.camera_active:
            return ToolResult(
                success=False,
                output="",
                error="Camera is currently turned OFF for privacy. Enable the camera first before inspecting visual input.",
            )
        obs = vision.capture_and_analyze()
        if obs is None:
            return ToolResult(success=False, output="", error="Unable to read a frame from the active webcam.")
        summary = vision.describe_latest_observation()
        return ToolResult(
            success=True,
            verified=True,
            output=summary,
            data={
                "faces": len(obs.faces),
                "hands": [h.gesture.value for h in obs.hands],
                "objects": [o.label for o in obs.objects],
            },
        )

    def _tool_list_hardware() -> ToolResult:
        ports = [{"device": p.device, "description": p.description} for p in list_serial_ports()]
        devices = hal.list_devices() if hal is not None else []
        return ToolResult(
            success=True,
            verified=True,
            output=(
                f"Registered HAL devices: {len(devices)}; Serial ports detected: "
                + (", ".join(p["device"] for p in ports) if ports else "none")
            ),
            data={"devices": devices, "serial_ports": ports, "estop_active": hal.estop_active if hal else False},
        )

    def _tool_read_sensor(device_id: str, command: str = "PING") -> ToolResult:
        if hal is None:
            return ToolResult(success=False, output="", error="Hardware HAL is not attached.")
        try:
            cmd = HardwareCommandType(command.strip().upper())
        except ValueError:
            return ToolResult(success=False, output="", error=f"Unsupported sensor command '{command}'.")
        if cmd not in READ_ONLY_HARDWARE_COMMANDS:
            return ToolResult(success=False, output="", error=f"'{cmd.value}' is not a read-only sensor command.")
        resp = hal.execute(device_id=device_id, command=cmd)
        if not resp.success:
            return ToolResult(success=False, output="", error=resp.error or "Hardware read failed.")
        summary = resp.raw_reply
        if resp.alerts:
            summary += " | ALERTS: " + "; ".join(resp.alerts)
        return ToolResult(success=True, verified=True, output=summary, data=resp.data)

    def _tool_control_actuator(device_id: str, command: str, params_json: str = "{}") -> ToolResult:
        if hal is None:
            return ToolResult(success=False, output="", error="Hardware HAL is not attached.")
        try:
            cmd = HardwareCommandType(command.strip().upper())
        except ValueError:
            return ToolResult(success=False, output="", error=f"Unsupported hardware command '{command}'.")
        if cmd not in ACTUATOR_COMMANDS:
            return ToolResult(success=False, output="", error=f"'{cmd.value}' is not an actuator command.")
        try:
            params: dict[str, Any] = json.loads(params_json) if params_json.strip() else {}
        except ValueError as exc:
            return ToolResult(success=False, output="", error=f"Invalid params_json: {exc}")
        # ToolRegistry has already obtained explicit user confirmation before invoking this handler.
        resp = hal.execute(device_id=device_id, command=cmd, params=params, pre_approved=True)
        if not resp.success:
            return ToolResult(success=False, output="", error=resp.error or "Hardware command failed.")
        return ToolResult(success=True, verified=True, output=resp.raw_reply, data=resp.data)

    tools = [
        ToolDefinition(
            name="get_current_time",
            description="Get the current local system time.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_time,
        ),
        ToolDefinition(
            name="get_current_date",
            description="Get today's local date.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_date,
        ),
        ToolDefinition(
            name="get_system_status",
            description="Check laptop CPU, RAM, disk usage, and battery percentage/charging state.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=get_system_status,
        ),
        ToolDefinition(
            name="get_running_processes",
            description="List top currently running programs and background processes on this computer.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Maximum number of processes to list (default 12)."},
                },
                "required": [],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=get_running_processes,
        ),
        ToolDefinition(
            name="calculate",
            description="Safely evaluate a mathematical expression (arithmetic, sqrt, sin, cos, log).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression like '(25 * 4) + sqrt(16)'."},
                },
                "required": ["expression"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=safe_calculate,
        ),
        ToolDefinition(
            name="list_permitted_files",
            description="List files and folders inside an allowed workspace directory.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Relative or permitted directory path."},
                },
                "required": [],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=lambda directory=".": list_permitted_files(directory=directory, allowed_roots=roots),
        ),
        ToolDefinition(
            name="search_permitted_files",
            description="Search filenames inside permitted directories.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Filename substring to search for."},
                    "directory": {"type": "string", "description": "Directory to search within."},
                },
                "required": ["query"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=lambda query, directory=".": search_permitted_files(
                query=query, directory=directory, allowed_roots=roots
            ),
        ),
        ToolDefinition(
            name="read_text_file",
            description="Read contents of a text or markdown file inside permitted directories.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to text file."},
                },
                "required": ["file_path"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=lambda file_path: read_text_file(file_path=file_path, allowed_roots=roots),
        ),
        ToolDefinition(
            name="read_pdf_file",
            description="Extract readable text from a PDF file inside permitted directories.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Path to PDF file."},
                },
                "required": ["file_path"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=lambda file_path: read_pdf_file(file_path=file_path, allowed_roots=roots),
        ),
        ToolDefinition(
            name="write_text_file",
            description="Create or update a text file inside permitted directories (requires user confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Target file path inside permitted directories."},
                    "content": {"type": "string", "description": "UTF-8 text content to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwriting (default false)."},
                },
                "required": ["file_path", "content"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=lambda file_path, content, append=False: write_text_file(
                file_path=file_path, content=content, allowed_roots=roots, append=append
            ),
        ),
        ToolDefinition(
            name="create_directory",
            description="Create a folder inside permitted directories.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Folder path inside permitted directories."},
                },
                "required": ["directory"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=lambda directory: create_directory(directory=directory, allowed_roots=roots),
        ),
        ToolDefinition(
            name="web_search",
            description="Search the web (read-only) for factual information when online.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                },
                "required": ["query"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=web_search,
        ),
        ToolDefinition(
            name="fetch_webpage_summary",
            description="Read plain text from a public HTTPS webpage URL.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public HTTPS URL."},
                },
                "required": ["url"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=fetch_webpage_summary,
        ),
        ToolDefinition(
            name="remember_fact",
            description=f"Save a structured persistent memory. Categories: {', '.join(MEMORY_CATEGORIES)}.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short lowercase key."},
                    "value": {"type": "string", "description": "Value to remember."},
                    "category": {"type": "string", "description": "Memory category (default: general)."},
                },
                "required": ["key", "value"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_remember,
        ),
        ToolDefinition(
            name="recall_fact",
            description="Retrieve a stored persistent memory by exact key.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Memory key to look up."},
                },
                "required": ["key"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_recall,
        ),
        ToolDefinition(
            name="search_memories",
            description="Search persistent long-term memories by relevance across keys, values, and categories.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or topic."},
                    "limit": {"type": "integer", "description": "Maximum results (default 10)."},
                },
                "required": ["query"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_search_memories,
        ),
        ToolDefinition(
            name="forget_fact",
            description="Delete a stored memory by key.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Memory key to delete."},
                },
                "required": ["key"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_forget,
        ),
        ToolDefinition(
            name="list_memories",
            description="List stored persistent memories, optionally filtered by category.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Optional category filter."},
                },
                "required": [],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_list_memories,
        ),
        ToolDefinition(
            name="organize_move_file",
            description="Move or rename a file within permitted directories (requires user confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "source_path": {"type": "string", "description": "Existing file path."},
                    "destination_path": {"type": "string", "description": "Target file path."},
                },
                "required": ["source_path", "destination_path"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=lambda source_path, destination_path: organize_move_file(
                source_path=source_path, destination_path=destination_path, allowed_roots=roots
            ),
        ),
        ToolDefinition(
            name="open_approved_app",
            description="Launch an allowlisted desktop app such as notepad, calculator, explorer, paint, vscode, edge, or chrome (requires user confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "Allowlisted application name."},
                },
                "required": ["app_name"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=open_approved_app,
        ),
        ToolDefinition(
            name="open_permitted_folder",
            description="Open a permitted project folder in Explorer or VS Code (requires user confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "directory": {"type": "string", "description": "Permitted folder path (default '.')."},
                    "editor": {"type": "string", "description": "'explorer' or 'vscode'."},
                },
                "required": [],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=lambda directory=".", editor="explorer": open_permitted_folder(
                directory=directory, allowed_roots=roots, editor=editor
            ),
        ),
        ToolDefinition(
            name="describe_camera_view",
            description="Inspect the local webcam (only when already enabled by the user) and report detected faces, gestures, and objects.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_describe_camera,
        ),
        ToolDefinition(
            name="list_hardware_devices",
            description="List connected USB serial ports and registered Arduino/ESP32 HAL devices.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_list_hardware,
        ),
        ToolDefinition(
            name="read_hardware_sensor",
            description="Read a sensor or PING a registered hardware device through the safety HAL.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "device_id": {"type": "string", "description": "Registered device ID."},
                    "command": {"type": "string", "description": "PING, READ_TEMP, READ_HUMIDITY, READ_MOTION, READ_ULTRASONIC, or READ_WATER_QUALITY."},
                },
                "required": ["device_id"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_read_sensor,
        ),
        ToolDefinition(
            name="control_hardware_actuator",
            description="Send an allowlisted actuator command (SET_LED, SET_RELAY, SET_SERVO) to a registered device (requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "device_id": {"type": "string", "description": "Registered device ID."},
                    "command": {"type": "string", "description": "SET_LED, SET_RELAY, or SET_SERVO."},
                    "params_json": {"type": "string", "description": "JSON object string, e.g. '{\"state\":\"ON\"}'."},
                },
                "required": ["device_id", "command"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=_tool_control_actuator,
        ),
    ]

    for tool in tools:
        registry.register(tool)

    return registry
