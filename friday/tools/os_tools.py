"""Safe, permission-scoped computer, file, document, and calculation tools."""

from __future__ import annotations

import ast
import math
import operator
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import psutil
from pypdf import PdfReader

from friday.tools.base import ToolResult

# Safe AST math evaluation operators
_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
}
_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

# Explicit application allowlist (no arbitrary shell execution)
APPROVED_WINDOWS_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "paint": "mspaint.exe",
}

_BLOCKED_FILENAMES = {".env", ".git", "id_rsa", "id_ed25519"}


def _eval_math_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent exceeds safe calculation limit.")
        return _BINARY_OPS[type(node.op)](_eval_math_node(node.left), right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_MATH_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Function '{node.func.id}' is not allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in calculations.")
        args = [_eval_math_node(arg) for arg in node.args]
        return func(*args)
    raise ValueError("Unsupported or unsafe expression in calculation.")


def safe_calculate(expression: str) -> ToolResult:
    """Evaluate a mathematical expression safely without using eval()."""
    expr = expression.strip()
    if not expr or len(expr) > 200:
        return ToolResult(success=False, output="", error="Expression must be 1-200 characters.")

    try:
        parsed = ast.parse(expr, mode="eval")
        value = _eval_math_node(parsed)
    except Exception as exc:  # noqa: BLE001
        return ToolResult(success=False, output="", error=f"Calculation failed: {exc}")

    return ToolResult(
        success=True,
        verified=True,
        output=f"{expr} = {value}",
        data={"expression": expr, "result": value},
    )


def get_system_status() -> ToolResult:
    """Retrieve CPU, RAM, disk, and battery metrics via psutil."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.cwd().anchor or Path.cwd()))
    battery = psutil.sensors_battery()

    battery_info: dict[str, Any] | None = None
    battery_line = "Battery: Not detected (desktop or unsupported sensor)"
    if battery is not None:
        plugged = "plugged in" if battery.power_plugged else "on battery"
        battery_line = f"Battery: {battery.percent:.0f}% ({plugged})"
        battery_info = {
            "percent": round(battery.percent, 1),
            "power_plugged": bool(battery.power_plugged),
            "secs_left": battery.secsleft,
        }

    output = "\n".join(
        [
            f"CPU Usage: {cpu_percent:.1f}%",
            f"RAM Usage: {mem.percent:.1f}% ({mem.used / (1024**3):.2f} / {mem.total / (1024**3):.2f} GB)",
            f"Disk Usage: {disk.percent:.1f}% ({disk.free / (1024**3):.1f} GB free)",
            battery_line,
        ]
    )
    return ToolResult(
        success=True,
        verified=True,
        output=output,
        data={
            "cpu_percent": cpu_percent,
            "memory_percent": mem.percent,
            "disk_percent": disk.percent,
            "battery": battery_info,
        },
    )


def _resolve_permitted_path(raw_path: str, allowed_roots: Iterable[Path]) -> Path:
    roots = [r.resolve() for r in allowed_roots]
    if not roots:
        raise PermissionError("No permitted directories are configured.")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = roots[0] / candidate
    resolved = candidate.resolve()

    if any(part in _BLOCKED_FILENAMES for part in resolved.parts):
        raise PermissionError(f"Access to protected path '{resolved.name}' is blocked.")

    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        raise PermissionError(f"Path '{raw_path}' is outside permitted directories.")

    return resolved


def list_permitted_files(
    directory: str = ".",
    allowed_roots: tuple[Path, ...] = (Path.cwd(),),
    limit: int = 50,
) -> ToolResult:
    """List files inside a permitted directory."""
    try:
        target = _resolve_permitted_path(directory, allowed_roots)
    except PermissionError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if not target.exists() or not target.is_dir():
        return ToolResult(success=False, output="", error=f"Directory not found: {directory}")

    entries: list[str] = []
    for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if item.name in _BLOCKED_FILENAMES or item.name.startswith("."):
            continue
        label = f"[DIR]  {item.name}" if item.is_dir() else f"[FILE] {item.name}"
        entries.append(label)
        if len(entries) >= max(1, min(limit, 200)):
            break

    output = "\n".join(entries) if entries else "(directory is empty)"
    return ToolResult(
        success=True,
        verified=True,
        output=output,
        data={"directory": str(target), "count": len(entries), "entries": entries},
    )


def search_permitted_files(
    query: str,
    directory: str = ".",
    allowed_roots: tuple[Path, ...] = (Path.cwd(),),
    limit: int = 25,
) -> ToolResult:
    """Search filenames recursively inside a permitted directory."""
    needle = query.strip().lower()
    if not needle:
        return ToolResult(success=False, output="", error="Search query cannot be empty.")

    try:
        root = _resolve_permitted_path(directory, allowed_roots)
    except PermissionError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if not root.exists() or not root.is_dir():
        return ToolResult(success=False, output="", error=f"Directory not found: {directory}")

    matches: list[str] = []
    for path in root.rglob("*"):
        if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
            continue
        if needle in path.name.lower():
            matches.append(str(path.relative_to(root)))
            if len(matches) >= max(1, min(limit, 100)):
                break

    output = "\n".join(matches) if matches else f"No files matching '{query}' found."
    return ToolResult(
        success=True,
        verified=True,
        output=output,
        data={"query": query, "matches": matches},
    )


def read_text_file(
    file_path: str,
    allowed_roots: tuple[Path, ...] = (Path.cwd(),),
    max_chars: int = 8000,
) -> ToolResult:
    """Read a UTF-8 text or markdown file inside permitted directories."""
    try:
        resolved = _resolve_permitted_path(file_path, allowed_roots)
    except PermissionError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if not resolved.exists() or not resolved.is_file():
        return ToolResult(success=False, output="", error=f"File not found: {file_path}")

    try:
        content = resolved.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return ToolResult(success=False, output="", error=f"Could not read file: {exc}")

    truncated = len(content) > max_chars
    snippet = content[:max_chars] + ("\n...[truncated]" if truncated else "")
    return ToolResult(
        success=True,
        verified=True,
        output=snippet,
        data={"path": str(resolved), "characters": len(content), "truncated": truncated},
    )


def read_pdf_file(
    file_path: str,
    allowed_roots: tuple[Path, ...] = (Path.cwd(),),
    max_pages: int = 10,
) -> ToolResult:
    """Extract text from a PDF document inside permitted directories using pypdf."""
    try:
        resolved = _resolve_permitted_path(file_path, allowed_roots)
    except PermissionError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if not resolved.exists() or not resolved.is_file():
        return ToolResult(success=False, output="", error=f"PDF not found: {file_path}")

    try:
        reader = PdfReader(str(resolved))
        pages_to_read = reader.pages[: max(1, min(max_pages, 50))]
        extracted = [page.extract_text() or "" for page in pages_to_read]
    except Exception as exc:  # noqa: BLE001
        return ToolResult(success=False, output="", error=f"Failed to read PDF: {exc}")

    text = "\n\n".join(chunk.strip() for chunk in extracted if chunk.strip())
    if not text:
        text = "(No extractable text found in the inspected PDF pages.)"

    return ToolResult(
        success=True,
        verified=True,
        output=text[:10000],
        data={
            "path": str(resolved),
            "total_pages": len(reader.pages),
            "pages_read": len(pages_to_read),
        },
    )


def organize_move_file(
    source_path: str,
    destination_path: str,
    allowed_roots: tuple[Path, ...] = (Path.cwd(),),
) -> ToolResult:
    """Move or rename a file strictly within permitted directories (requires confirmation)."""
    try:
        src = _resolve_permitted_path(source_path, allowed_roots)
        dst = _resolve_permitted_path(destination_path, allowed_roots)
    except PermissionError as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if not src.exists():
        return ToolResult(success=False, output="", error=f"Source does not exist: {source_path}")
    if dst.exists():
        return ToolResult(success=False, output="", error=f"Destination already exists: {destination_path}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    verified = dst.exists() and not src.exists()
    if not verified:
        return ToolResult(success=False, output="", error="Move could not be verified on disk.")

    return ToolResult(
        success=True,
        verified=True,
        output=f"Moved '{src.name}' to '{dst}'.",
        data={"source": str(src), "destination": str(dst)},
    )


def open_approved_app(app_name: str) -> ToolResult:
    """Launch an explicitly allowlisted desktop application without shell execution."""
    key = app_name.strip().lower()
    exe_name = APPROVED_WINDOWS_APPS.get(key)
    if exe_name is None:
        allowed = ", ".join(sorted(APPROVED_WINDOWS_APPS))
        return ToolResult(
            success=False,
            output="",
            error=f"Application '{app_name}' is not allowlisted. Allowed: {allowed}",
        )

    exe_path = shutil.which(exe_name)
    if exe_path is None:
        return ToolResult(success=False, output="", error=f"Executable '{exe_name}' was not found.")

    try:
        proc = subprocess.Popen([exe_path], shell=False)
    except OSError as exc:
        return ToolResult(success=False, output="", error=f"Failed to launch '{exe_name}': {exc}")

    return ToolResult(
        success=True,
        verified=proc.pid > 0,
        output=f"Launched {exe_name} (PID {proc.pid}).",
        data={"app": key, "executable": exe_path, "pid": proc.pid},
    )
