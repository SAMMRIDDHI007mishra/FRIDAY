"""Builds and registers FRIDAY's built-in toolset onto a ToolRegistry."""

from __future__ import annotations

from pathlib import Path

from commands.date_commands import get_date
from commands.time_commands import get_time
from friday.memory.store import MEMORY_CATEGORIES, MemoryStore, is_potentially_sensitive
from friday.tools.base import PermissionLevel, ToolDefinition, ToolResult
from friday.tools.os_tools import (
    get_system_status,
    list_permitted_files,
    open_approved_app,
    organize_move_file,
    read_pdf_file,
    read_text_file,
    safe_calculate,
    search_permitted_files,
)
from friday.tools.registry import ConfirmationCallback, ToolRegistry
from memory import MEMORY_FILE


def build_default_registry(
    memory_path: Path = MEMORY_FILE,
    memory_store: MemoryStore | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
    confirmation_callback: ConfirmationCallback | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with safe read-only, memory, and confirmation-gated tools."""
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
            description="Launch an allowlisted desktop app such as notepad, calculator, or explorer (requires user confirmation).",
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
    ]

    for tool in tools:
        registry.register(tool)

    return registry
