"""Regression tests for request security, timeouts, voice sessions, dates, and streaming."""

import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest

from friday import FridayEngine
from friday.audio import VoiceConfig, VoiceMode, VoiceSubsystem
from friday.audio.tts import UnifiedWindowsTTS
from friday.brain.base import BrainResponse, ChatMessage, LLMProvider, LLMProviderError, ToolCall
from friday.brain.openai_provider import OpenAIProvider
from friday.tasks.manager import TaskManager, _next_occurrence, parse_natural_datetime
from friday.tools.base import PermissionLevel, ToolDefinition, ToolResult
from friday.tools.os_tools import safe_calculate
from friday.ui import create_workstation_app
from friday.vision import VisionSubsystem


@pytest.fixture
def engine(tmp_path: Path) -> FridayEngine:
    return FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Sam", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        allowed_roots=(tmp_path,),
        auto_discover_provider=False,
    )


@pytest.fixture
def client(engine: FridayEngine, tmp_path: Path):
    voice = VoiceSubsystem(engine=engine, config=VoiceConfig(speak_replies=False))
    app = create_workstation_app(engine=engine, voice=voice, vision=VisionSubsystem(models_dir=tmp_path / "none"))
    return app.test_client()


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_other_sites_cannot_reach_the_api(client, headers) -> None:
    client.post("/api/hardware/estop")
    assert client.post("/api/hardware/estop/clear", headers=headers).status_code == 403
    assert client.get("/api/memory", headers=headers).status_code == 403
    assert client.get("/api/hardware/status").get_json()["estop_active"] is True


def test_same_origin_requests_are_allowed(client) -> None:
    for host in ("localhost:5000", "127.0.0.1:5000", "[::1]:5000"):
        res = client.post("/api/hardware/estop/clear", headers={"Host": host, "Origin": f"http://{host}"})
        assert res.status_code == 200


@pytest.mark.parametrize(
    ("url", "body", "status"),
    [
        ("/api/reminders/1/snooze", {"minutes": "x"}, 400),
        ("/api/vision/start", {"camera_index": "x"}, 400),
        ("/api/voice/config", {"volume": "NaN"}, 400),
        ("/api/chat", ["not", "an", "object"], 400),
        ("/api/settings", {"briefing_time": "25:99"}, 400),
        ("/api/settings", {"allowed_paths": "C:/"}, 400),
        ("/api/tasks", {"title": "x", "due": "nxt fridy"}, 400),
        ("/api/nope", {}, 404),
    ],
)
def test_bad_input_returns_json_errors(client, url, body, status) -> None:
    res = client.post(url, json=body)
    assert res.status_code == status
    assert res.get_json()["error"]


def test_settings_apply_live_and_persist(client, engine) -> None:
    res = client.post("/api/settings", json={"user_name": "Asha", "calendar_url": "webcal://cal.example/a.ics"})
    assert res.get_json()["calendar_url"] == "https://cal.example/a.ics"
    assert engine.user_name == "Asha"
    assert "Asha" in engine.config_path.read_text(encoding="utf-8")


def test_hung_tool_returns_at_its_timeout_and_is_announced(engine) -> None:
    release = threading.Event()
    engine.registry.register(
        ToolDefinition(
            name="hang",
            description="",
            parameters_schema={},
            permission=PermissionLevel.READ_ONLY,
            handler=lambda: ToolResult(success=release.wait(10), output="late"),
            timeout_seconds=0.1,
        )
    )
    started = time.monotonic()
    result = engine.registry.execute("hang")
    release.set()
    assert time.monotonic() - started < 2
    assert "timed out" in result.error
    assert engine.event_bus.since(0)[-1].payload["success"] is False


def test_calculator_rejects_huge_powers_quickly() -> None:
    started = time.monotonic()
    assert safe_calculate("((9**999)**999)**999").success is False
    assert time.monotonic() - started < 1
    assert safe_calculate("2**64").data["result"] == 2**64


@pytest.mark.parametrize(
    ("text", "minutes"),
    [("in 30m", 30), ("30 minutes", 30), ("in 2h", 120), ("half an hour", 30), ("in an hour", 60), ("1.5 hours", 90)],
)
def test_relative_times(text: str, minutes: int) -> None:
    now = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
    assert (parse_natural_datetime(text, now=now) - now).total_seconds() == minutes * 60


def test_unreadable_due_date_is_rejected_and_monthly_uses_calendar(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="due date"):
        TaskManager(db_path=tmp_path / "t.db").create_task("x", due="nxt fridy")
    jan31 = datetime(2027, 1, 31, 12, 0).astimezone(timezone.utc)
    nxt = _next_occurrence(jan31, "monthly").astimezone()
    assert (nxt.month, nxt.day, nxt.hour) == (2, 28, 12)


def test_restarting_voice_never_leaves_old_threads(engine, monkeypatch) -> None:
    voice = VoiceSubsystem(engine=engine, config=VoiceConfig(speak_replies=False))
    monkeypatch.setattr(voice, "_listen_loop", lambda stop, _a, _u: stop.wait(5))
    before = threading.active_count()
    for _ in range(4):
        voice.start_listening(VoiceMode.CONTINUOUS)
        voice.stop_listening()
    voice.start_listening(VoiceMode.CONTINUOUS)
    time.sleep(0.6)
    assert threading.active_count() - before == 2
    voice.stop_listening()


def test_tts_plays_streamed_sentences_in_order_and_stops_on_interrupt() -> None:
    tts = UnifiedWindowsTTS()
    played: list[int] = []
    gate = threading.Event()
    tts._synthesize = lambda text: (np.full(4, len(text), dtype=np.float32), 24000)  # type: ignore[method-assign]
    tts._play_pcm = lambda pcm, sr, gen: (gate.wait(2), played.append(int(pcm[0])))  # type: ignore[method-assign]
    reply = tts.begin_reply()
    for text in ("a", "bb", "ccc"):
        assert tts.enqueue(text, reply)
    assert tts.is_speaking()
    gate.set()
    deadline = time.monotonic() + 3
    while tts.is_speaking() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert played == [1, 2, 3]
    tts.stop()
    assert tts.enqueue("stale", reply) is False
    assert not tts.is_speaking()
    tts.shutdown()


class _ScriptedProvider(LLMProvider):
    """Streams scripted steps; each step is a BrainResponse or an exception."""

    name = "scripted"
    model = "m"

    def __init__(self, *steps) -> None:
        self.steps = list(steps)

    def is_available(self) -> bool:
        return True

    def generate(self, messages, tools=None, temperature=0.7) -> BrainResponse:
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def test_streaming_reports_tool_steps_live(engine) -> None:
    engine.provider = _ScriptedProvider(
        BrainResponse(text="", tool_calls=[ToolCall("1", "calculate", {"expression": "2+2"}), ToolCall("2", "get_current_date")]),
        BrainResponse(text="It is 4."),
    )
    events = list(engine.stream_command("explain this program"))
    kinds = [(e["type"], e.get("name"), e.get("status")) for e in events]
    assert kinds == [
        ("tool", "calculate", "running"),
        ("tool", "get_current_date", "running"),
        ("tool", "calculate", "done"),
        ("tool", "get_current_date", "done"),
        ("token", None, None),
        ("done", None, None),
    ]
    assert events[-1]["tools_used"] == ["calculate", "get_current_date"]


def test_stream_failure_after_a_tool_does_not_run_it_again(engine) -> None:
    runs: list[int] = []
    engine.registry.register(
        ToolDefinition("once", "", {}, PermissionLevel.REVERSIBLE, lambda: (runs.append(1), ToolResult(True, "ok"))[1])
    )
    engine.provider = _ScriptedProvider(
        BrainResponse(text="", tool_calls=[ToolCall("1", "once")]), LLMProviderError("quota exceeded")
    )
    done = list(engine.stream_command("do the thing"))[-1]
    assert runs == [1]
    assert done["provider"] == "rules" and "quota exceeded" in done["error"]


def test_openai_stream_assembles_fragmented_tool_calls() -> None:
    lines = [
        '{"choices":[{"delta":{"content":"Let me check. "}}]}',
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"calculate","arguments":"{\\"expr"}}]}}]}',
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ession\\":\\"1+1\\"}"}}]}}]}',
        "[DONE]",
    ]
    body = "".join(f"data: {line}\n\n" for line in lines)
    provider = OpenAIProvider(api_key="k", transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=body)))
    *tokens, final = provider.stream_events([ChatMessage("user", "hi")], tools=[{"name": "calculate"}])
    assert tokens == ["Let me check. "]
    assert final.tool_calls == [ToolCall("c1", "calculate", {"expression": "1+1"})]


def test_live_stream_sends_snapshot_and_conversation_survives_reload(client) -> None:
    client.post("/api/chat", json={"message": "calculate 2+2"})
    assert [m["role"] for m in client.get("/api/conversation").get_json()["messages"]] == ["user", "assistant"]
    res = client.get("/api/live")
    stream = iter(res.response)
    next(stream)
    assert b'"confirmations"' in next(stream)
    res.close()
    client.delete("/api/conversation")
    assert client.get("/api/conversation").get_json()["messages"] == []


def test_camera_preview_runs_in_background_only_while_watched(tmp_path: Path, monkeypatch) -> None:
    class FakeCamera:
        reads = 0

        def __init__(self, *_a) -> None: ...
        def isOpened(self) -> bool: return True
        def grab(self) -> bool: return True
        def release(self) -> None: ...
        def read(self):
            FakeCamera.reads += 1
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

    monkeypatch.setattr("friday.vision.subsystem.cv2.VideoCapture", FakeCamera)
    vision = VisionSubsystem(models_dir=tmp_path / "none")
    assert vision.start_camera()
    time.sleep(0.4)
    assert FakeCamera.reads == 0
    deadline = time.monotonic() + 3
    while vision.view_frame()[0] < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert vision.view_frame()[0] >= 3
    client = create_workstation_app(vision=vision, engine=FridayEngine(
        config_path=tmp_path / "c.json", memory_path=tmp_path / "m.json", auto_discover_provider=False)).test_client()
    stream = client.get("/api/vision/stream")
    assert b"image/jpeg" in next(iter(stream.response))
    stream.close()
    vision.stop_camera()
    assert vision.view_frame()[1] is None


def test_page_assets_exist_and_need_no_other_site(client) -> None:
    html = client.get("/").get_data(as_text=True)
    assets = re.findall(r'(?:src|href)="(/static/[^"]+)"', html)
    assert len(assets) >= 4
    for name in ["/static/js/core.js", "/static/js/chat.js", "/static/js/panels.js", "/static/js/presence.js", *assets]:
        assert client.get(name).status_code == 200, name
    assert not re.search(r'(?:src|href)="https?:', html)
