"""Tests for permissioned tools, OS/PDF safety, timeouts, and the bounded AgentLoop."""

import time
from pathlib import Path
from typing import Any

from friday import FridayEngine
from friday.brain import BrainResponse, ChatMessage, LLMProvider, ToolCall
from friday.core import AgentLoop
from friday.tools import PermissionLevel, ToolDefinition, ToolRegistry, ToolResult, build_default_registry
from friday.tools.os_tools import read_pdf_file, safe_calculate


def _minimal_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid single-page PDF containing literal text for real PdfReader testing."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(body)


def test_registry_blocks_unlisted_and_prohibited_tools() -> None:
    registry = ToolRegistry()
    assert registry.execute("arbitrary_shell").success is False

    import pytest

    with pytest.raises(ValueError, match="prohibited"):
        registry.register(
            ToolDefinition(
                name="raw_shell",
                description="unsafe",
                parameters_schema={"type": "object", "properties": {}},
                permission=PermissionLevel.PROHIBITED,
                handler=lambda: ToolResult(success=True, output="ok"),
            )
        )


def test_registry_enforces_timeout() -> None:
    registry = ToolRegistry()

    def slow_tool() -> ToolResult:
        time.sleep(0.35)
        return ToolResult(success=True, verified=True, output="done")

    registry.register(
        ToolDefinition(
            name="slow_tool",
            description="sleeps",
            parameters_schema={"type": "object", "properties": {}, "required": []},
            permission=PermissionLevel.READ_ONLY,
            handler=slow_tool,
            timeout_seconds=0.05,
        )
    )

    result = registry.execute("slow_tool")
    assert result.success is False
    assert result.verified is False
    assert "timed out" in (result.error or "").lower()


def test_registry_enforces_confirmation_and_records_history(tmp_path: Path) -> None:
    src = tmp_path / "draft.txt"
    dst = tmp_path / "archive" / "draft.txt"
    src.write_text("notes", encoding="utf-8")

    # Denied when no callback is provided
    registry = build_default_registry(memory_path=tmp_path / "mem.json", allowed_roots=(tmp_path,))
    denied = registry.execute("organize_move_file", {"source_path": "draft.txt", "destination_path": "archive/draft.txt"})
    assert denied.success is False
    assert src.exists()

    # Denied by user callback
    registry.set_confirmation_callback(lambda _tool, _args: False)
    cancelled = registry.execute("organize_move_file", {"source_path": "draft.txt", "destination_path": "archive/draft.txt"})
    assert cancelled.success is False
    assert src.exists()

    # Approved by user callback
    registry.set_confirmation_callback(lambda _tool, _args: True)
    approved = registry.execute("organize_move_file", {"source_path": "draft.txt", "destination_path": "archive/draft.txt"})
    assert approved.success is True
    assert approved.verified is True
    assert dst.exists() and not src.exists()
    assert len(registry.history()) == 3


def test_safe_calculate_allows_math_and_blocks_code_injection() -> None:
    ok = safe_calculate("(12 * 4) + sqrt(16)")
    assert ok.success is True
    assert ok.data["result"] == 52.0

    blocked = safe_calculate("__import__('os').system('echo hacked')")
    assert blocked.success is False


def test_file_tools_prevent_traversal_and_read_real_pdf(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=123", encoding="utf-8")
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_minimal_pdf_bytes("FRIDAY Engineering Notes"))

    registry = build_default_registry(memory_path=tmp_path / "mem.json", allowed_roots=(tmp_path,))

    # Traversal outside allowed_roots must fail
    traversal = registry.execute("read_text_file", {"file_path": "../outside.txt"})
    assert traversal.success is False

    # Reading .env even inside allowed root must fail
    secret_read = registry.execute("read_text_file", {"file_path": ".env"})
    assert secret_read.success is False

    # Real PDF text extraction
    pdf_res = read_pdf_file("sample.pdf", allowed_roots=(tmp_path,))
    assert pdf_res.success is True
    assert "FRIDAY Engineering Notes" in pdf_res.output


def test_engine_offline_system_status_and_calculate(tmp_path: Path) -> None:
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )

    status = engine.process_command("check battery")
    assert status.intent == "system_status"
    assert "CPU Usage:" in status.text
    assert "get_system_status" in status.tools_used

    calc = engine.process_command("calculate 2 ** 10")
    assert calc.intent == "calculate"
    assert "1024" in calc.text


class ScriptedToolProvider(LLMProvider):
    """Test double that returns a scripted sequence of BrainResponses."""

    def __init__(self, responses: list[BrainResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return "scripted"

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        self.calls.append(messages)
        if not self._responses:
            return BrainResponse(text="Done.", provider=self.name)
        return self._responses.pop(0)


def test_agent_loop_executes_tool_verifies_and_responds(tmp_path: Path) -> None:
    registry = build_default_registry(memory_path=tmp_path / "mem.json", allowed_roots=(tmp_path,))
    provider = ScriptedToolProvider(
        [
            BrainResponse(
                text="",
                tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "6 * 7"})],
                provider="scripted",
            ),
            BrainResponse(text="6 times 7 is 42.", provider="scripted"),
        ]
    )

    agent = AgentLoop(provider=provider, registry=registry, max_steps=5)
    result = agent.run(system_prompt="You are FRIDAY.", history=[], user_input="What is 6 * 7?")

    assert result.text == "6 times 7 is 42."
    assert result.tools_used == ["calculate"]
    assert result.steps_taken == 2
    assert result.terminated_early is False
    # Verify tool output was actually passed to the second LLM call
    tool_msgs = [m for m in provider.calls[1] if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert '"verified": true' in tool_msgs[0].content


def test_agent_loop_halts_repeated_identical_tool_calls(tmp_path: Path) -> None:
    registry = build_default_registry(memory_path=tmp_path / "mem.json", allowed_roots=(tmp_path,))
    repeated = BrainResponse(
        text="",
        tool_calls=[ToolCall(id="loop", name="get_current_time", arguments={})],
        provider="scripted",
    )
    provider = ScriptedToolProvider([repeated, repeated, repeated])

    agent = AgentLoop(provider=provider, registry=registry, max_steps=5)
    result = agent.run(system_prompt="You are FRIDAY.", history=[], user_input="Loop test")

    assert result.terminated_early is True
    assert len(result.tools_used) == 1


def test_running_processes_write_file_and_ssrf_guards(tmp_path: Path) -> None:
    from friday.tools.os_tools import fetch_webpage_summary, get_running_processes

    proc_res = get_running_processes(limit=5)
    assert proc_res.success is True
    assert proc_res.data["total_count"] > 0

    # SSRF guard must block localhost and non-HTTPS URLs
    assert fetch_webpage_summary("http://example.com").success is False
    assert fetch_webpage_summary("https://127.0.0.1/secret").success is False

    # Write & create directory inside allowed root with confirmation
    registry = build_default_registry(
        memory_path=tmp_path / "mem.json",
        allowed_roots=(tmp_path,),
        confirmation_callback=lambda _t, _a: True,
    )
    mk = registry.execute("create_directory", {"directory": "notes"})
    assert mk.success is True
    wr = registry.execute("write_text_file", {"file_path": "notes/todo.txt", "content": "test"})
    assert wr.success is True
    assert (tmp_path / "notes" / "todo.txt").read_text(encoding="utf-8") == "test"

    # Write to .env must still be blocked even with confirmation
    env_wr = registry.execute("write_text_file", {"file_path": ".env", "content": "bad"})
    assert env_wr.success is False

