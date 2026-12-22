"""Builds and registers FRIDAY's built-in toolset onto a ToolRegistry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from commands.date_commands import get_date
from commands.time_commands import get_time
from friday.events import EventBus
from friday.hardware.models import ACTUATOR_COMMANDS, READ_ONLY_HARDWARE_COMMANDS, HardwareCommandType
from friday.hardware.transports import list_serial_ports
from friday.memory.store import MEMORY_CATEGORIES, MemoryStore, is_potentially_sensitive
from friday.tasks.manager import RECURRENCE_OPTIONS, TASK_PRIORITIES, TaskManager, format_local_time
from friday.tools.base import PermissionLevel, ToolDefinition, ToolResult
from friday.tools.os_tools import (
    create_directory,
    fetch_webpage_summary,
    get_running_processes,
    get_system_status,
    list_permitted_files,
    open_approved_app,
    open_permitted_folder,
    open_website,
    organize_move_file,
    read_pdf_file,
    read_text_file,
    run_approved_script,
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
    task_manager: TaskManager | None = None,
    event_bus: EventBus | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry populated with safe read-only, memory, task, web, OS, vision, and hardware tools."""
    roots = allowed_roots or (Path.cwd(),)
    store = memory_store or MemoryStore(
        db_path=memory_path.with_suffix(".db"),
        legacy_json_path=memory_path,
    )
    tasks = task_manager or TaskManager(db_path=store.db_path)
    registry = ToolRegistry(confirmation_callback=confirmation_callback, event_bus=event_bus)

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
        if event_bus is not None:
            event_bus.publish("memory_updated", "memory", {"action": "upsert", "key": rec.key, "category": rec.category})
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

    def _tool_search_episodes(query: str, days: int = 30) -> ToolResult:
        eps = store.search_episodes(query=query, days=days if days > 0 else None, limit=8)
        if not eps:
            return ToolResult(success=True, verified=True, output=f"No past conversation entries matched '{query}'.")
        lines = [f"- [{ep.created_at[:16].replace('T', ' ')}] {ep.role}: {ep.content[:240]}" for ep in eps]
        return ToolResult(success=True, verified=True, output="\n".join(lines), data={"count": len(eps)})

    def _tool_create_task(
        title: str,
        due: str = "",
        priority: str = "medium",
        category: str = "general",
        description: str = "",
        recurrence: str = "none",
    ) -> ToolResult:
        try:
            rec = tasks.create_task(
                title=title,
                description=description,
                category=category,
                priority=priority,
                due=due or None,
                recurrence=recurrence,
            )
        except ValueError as exc:
            return ToolResult(success=False, output="", error=str(exc))
        if event_bus is not None:
            event_bus.publish("task_updated", "tasks", {"action": "created", "id": rec.id, "title": rec.title})
        return ToolResult(
            success=True,
            verified=True,
            output=f"Created task #{rec.id}: '{rec.title}' [priority={rec.priority}, category={rec.category}, due={format_local_time(rec.due_at)}].",
            data={"id": rec.id, "title": rec.title, "due_at": rec.due_at},
        )

    def _tool_list_tasks(status: str = "pending", category: str = "") -> ToolResult:
        items = tasks.list_tasks(status=status, category=category or None, limit=25)
        if not items:
            return ToolResult(success=True, verified=True, output=f"No {status} tasks found.")
        lines = [
            f"- #{t.id} [{t.priority}/{t.status}] ({t.category}) {t.title} — due: {format_local_time(t.due_at)}"
            for t in items
        ]
        return ToolResult(success=True, verified=True, output="\n".join(lines), data={"count": len(items)})

    def _tool_update_task(
        task_ref: str,
        due: str = "",
        priority: str = "",
        title: str = "",
        category: str = "",
    ) -> ToolResult:
        found = tasks.find_task(task_ref)
        if found is None:
            return ToolResult(success=False, output="", error=f"Could not find task matching '{task_ref}'.")
        try:
            updated = tasks.update_task(
                found.id,
                title=title or None,
                category=category or None,
                priority=priority or None,
                due=due if due != "" else None,
            )
        except ValueError as exc:
            return ToolResult(success=False, output="", error=str(exc))
        if updated is None:
            return ToolResult(success=False, output="", error="Task update failed.")
        if event_bus is not None:
            event_bus.publish("task_updated", "tasks", {"action": "updated", "id": updated.id, "title": updated.title})
        return ToolResult(
            success=True,
            verified=True,
            output=f"Updated task #{updated.id}: '{updated.title}' [priority={updated.priority}, due={format_local_time(updated.due_at)}].",
            data={"id": updated.id, "due_at": updated.due_at},
        )

    def _tool_complete_task(task_ref: str) -> ToolResult:
        found = tasks.find_task(task_ref)
        if found is None:
            return ToolResult(success=False, output="", error=f"Could not find task matching '{task_ref}'.")
        done = tasks.complete_task(found.id)
        if done is None:
            return ToolResult(success=False, output="", error="Could not complete task.")
        if event_bus is not None:
            event_bus.publish("task_updated", "tasks", {"action": "completed", "id": done.id, "title": done.title})
        return ToolResult(success=True, verified=True, output=f"Completed task #{done.id}: '{done.title}'.")

    def _tool_delete_task(task_ref: str) -> ToolResult:
        found = tasks.find_task(task_ref)
        if found is None:
            return ToolResult(success=False, output="", error=f"Could not find task matching '{task_ref}'.")
        ok = tasks.delete_task(found.id)
        if ok and event_bus is not None:
            event_bus.publish("task_updated", "tasks", {"action": "deleted", "id": found.id})
        return ToolResult(success=ok, verified=ok, output=f"Deleted task #{found.id}: '{found.title}'." if ok else "")

    def _tool_create_reminder(message: str, when: str, recurrence: str = "none") -> ToolResult:
        try:
            rem = tasks.create_reminder(message=message, when=when, recurrence=recurrence)
        except ValueError as exc:
            return ToolResult(success=False, output="", error=str(exc))
        if event_bus is not None:
            event_bus.publish("task_updated", "reminders", {"action": "reminder_created", "id": rem.id, "message": rem.message})
        return ToolResult(
            success=True,
            verified=True,
            output=f"Reminder #{rem.id} scheduled for {format_local_time(rem.remind_at)}: '{rem.message}' (recurrence: {rem.recurrence}).",
            data={"id": rem.id, "remind_at": rem.remind_at},
        )

    def _tool_list_reminders(status: str = "active") -> ToolResult:
        items = tasks.list_reminders(status=status, limit=25)
        if not items:
            return ToolResult(success=True, verified=True, output=f"No {status} reminders.")
        lines = [f"- #{r.id} [{r.status}/{r.recurrence}] {r.message} — at {format_local_time(r.remind_at)}" for r in items]
        return ToolResult(success=True, verified=True, output="\n".join(lines), data={"count": len(items)})

    def _tool_snooze_reminder(reminder_id: int, minutes: int = 30) -> ToolResult:
        updated = tasks.snooze_reminder(reminder_id, minutes=minutes)
        if updated is None:
            return ToolResult(success=False, output="", error=f"Reminder #{reminder_id} not found.")
        return ToolResult(
            success=True,
            verified=True,
            output=f"Snoozed reminder #{updated.id} until {format_local_time(updated.remind_at)}.",
        )

    def _tool_daily_summary() -> ToolResult:
        text = tasks.format_daily_summary_text()
        return ToolResult(success=True, verified=True, output=text)

    def _tool_describe_camera(focus: str = "general") -> ToolResult:
        if vision is None:
            return ToolResult(success=False, output="", error="Vision subsystem is not attached.")
        if not vision.camera_active:
            return ToolResult(
                success=False,
                output="",
                error="The camera is currently turned off. Please enable it first so I can look.",
            )
        obs = vision.capture_and_analyze(force_objects=True)
        if obs is None:
            return ToolResult(success=False, output="", error="I couldn't read a frame from the camera right now.")
        summary = (
            vision.describe_scene(focus=focus)
            if hasattr(vision, "describe_scene")
            else vision.describe_latest_observation()
        )
        return ToolResult(
            success=True,
            verified=True,
            output=summary,
            data={"focus": focus, "faces": len(obs.faces), "objects": [o.label for o in obs.objects]},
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
            name="open_website",
            description="Open a public HTTPS website or search YouTube/GitHub/Google in the default browser (requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public HTTPS URL (optional if site is provided)."},
                    "site": {"type": "string", "description": "Supported shortcut site: 'youtube', 'github', 'google', or 'duckduckgo'."},
                    "search_query": {"type": "string", "description": "Optional search query for the site."},
                },
                "required": [],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=open_website,
        ),
        ToolDefinition(
            name="run_approved_script",
            description="Execute a local Python (.py) script strictly inside permitted directories without shell (requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "script_path": {"type": "string", "description": "Path to .py script inside permitted directories."},
                    "args": {"type": "string", "description": "Optional space-separated arguments."},
                },
                "required": ["script_path"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=lambda script_path, args="": run_approved_script(
                script_path=script_path, args=args, allowed_roots=roots
            ),
        ),
        ToolDefinition(
            name="search_past_conversations",
            description="Search persistent episodic memory from earlier sessions (e.g., what was discussed yesterday).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic or phrase to search for."},
                    "days": {"type": "integer", "description": "Optional lookback window in days (default 30)."},
                },
                "required": ["query"],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_search_episodes,
        ),
        ToolDefinition(
            name="create_task",
            description=f"Create a persistent task. Priorities: {', '.join(TASK_PRIORITIES)}. Recurrence: {', '.join(RECURRENCE_OPTIONS)}.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short task title."},
                    "due": {"type": "string", "description": "Optional deadline like 'tomorrow at 7 PM', 'friday', or ISO date."},
                    "priority": {"type": "string", "description": "low, medium, high, or urgent."},
                    "category": {"type": "string", "description": "Task category (e.g., study, project, personal)."},
                    "description": {"type": "string", "description": "Optional details."},
                    "recurrence": {"type": "string", "description": "none, daily, weekly, or monthly."},
                },
                "required": ["title"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_create_task,
        ),
        ToolDefinition(
            name="list_tasks",
            description="List persistent tasks filtered by status ('pending', 'completed', 'all') and optional category.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "description": "pending, completed, or all."},
                    "category": {"type": "string", "description": "Optional category filter."},
                },
                "required": [],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_list_tasks,
        ),
        ToolDefinition(
            name="update_task",
            description="Modify an existing task's deadline, priority, title, or category.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "task_ref": {"type": "string", "description": "Task ID or substring of task title."},
                    "due": {"type": "string", "description": "New deadline (e.g., 'friday', 'tomorrow at 9am')."},
                    "priority": {"type": "string", "description": "New priority."},
                    "title": {"type": "string", "description": "New title."},
                    "category": {"type": "string", "description": "New category."},
                },
                "required": ["task_ref"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_update_task,
        ),
        ToolDefinition(
            name="complete_task",
            description="Mark a task as completed by ID or title match.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "task_ref": {"type": "string", "description": "Task ID or title match."},
                },
                "required": ["task_ref"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_complete_task,
        ),
        ToolDefinition(
            name="delete_task",
            description="Permanently delete a task by ID or title match (requires confirmation).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "task_ref": {"type": "string", "description": "Task ID or title match."},
                },
                "required": ["task_ref"],
            },
            permission=PermissionLevel.REQUIRES_CONFIRMATION,
            handler=_tool_delete_task,
        ),
        ToolDefinition(
            name="create_reminder",
            description="Schedule a persistent reminder that survives restarts (e.g., 'tomorrow at 7 PM', 'in 30 minutes').",
            parameters_schema={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "What to remind the user about."},
                    "when": {"type": "string", "description": "Natural-language time or ISO datetime."},
                    "recurrence": {"type": "string", "description": "none, daily, weekly, or monthly."},
                },
                "required": ["message", "when"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_create_reminder,
        ),
        ToolDefinition(
            name="list_reminders",
            description="List scheduled reminders ('active', 'triggered', 'dismissed', 'all').",
            parameters_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "description": "Reminder status filter."},
                },
                "required": [],
            },
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_list_reminders,
        ),
        ToolDefinition(
            name="snooze_reminder",
            description="Snooze a reminder by a number of minutes (default 30).",
            parameters_schema={
                "type": "object",
                "properties": {
                    "reminder_id": {"type": "integer", "description": "Numeric reminder ID."},
                    "minutes": {"type": "integer", "description": "Minutes to snooze (default 30)."},
                },
                "required": ["reminder_id"],
            },
            permission=PermissionLevel.REVERSIBLE,
            handler=_tool_snooze_reminder,
        ),
        ToolDefinition(
            name="daily_summary",
            description="Summarize pending tasks, overdue items, upcoming deadlines, and active reminders.",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=_tool_daily_summary,
        ),
        ToolDefinition(
            name="describe_camera_view",
            description="Look through the local webcam (only when already enabled) and describe what is visible in natural language without technical scores. Set focus to 'general', 'held_object', or 'expression'.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "focus": {
                        "type": "string",
                        "description": "'general' (scene), 'held_object' (object in hand), or 'expression' (visible facial cues).",
                    },
                },
                "required": [],
            },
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
