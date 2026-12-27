"""Tests for documents, semantic search, briefing, calendar, MCP, AI vision, and the tray app."""

import io
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from friday import FridayEngine
from friday.audio import VoiceConfig, VoiceSubsystem
from friday.brain.embeddings import Embedder
from friday.brain.openai_provider import OpenAIProvider
from friday.briefing import BriefingService
from friday.knowledge import DocumentIndex
from friday.memory.store import MemoryStore
from friday.tasks.manager import TaskManager
from friday.tools.mcp_client import McpManager
from friday.tools.registry import ToolRegistry
from friday.ui import create_workstation_app


@pytest.fixture
def engine(tmp_path: Path) -> FridayEngine:
    return FridayEngine(
        config={"user_name": "Sam"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        allowed_roots=(tmp_path,),
        auto_discover_provider=False,
    )


def _concept_embedder(db: Path, calls: list | None = None) -> Embedder:
    """Fake Ollama whose vectors encode one shared concept: animals."""

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        if calls is not None:
            calls.extend(texts)
        animal = ("puppy", "dog", "labrador", "pet")
        return httpx.Response(
            200, json={"embeddings": [[1, 0.1] if any(w in t.lower() for w in animal) else [0.1, 1] for t in texts]}
        )

    return Embedder(db, mode="ollama", transport=httpx.MockTransport(handler))


def test_documents_upload_search_cite_and_remove(engine, tmp_path: Path) -> None:
    voice = VoiceSubsystem(engine=engine, config=VoiceConfig(speak_replies=False))
    client = create_workstation_app(engine=engine, voice=voice).test_client()
    body = ("Filler paragraph about nothing. " * 80) + "Avogadro's constant is 6.022e23 per mole."
    res = client.post("/api/documents", data={"file": (io.BytesIO(body.encode()), "../../chem notes.txt")})
    assert res.status_code == 200
    doc = res.get_json()["document"]
    assert doc["name"] == "chem notes.txt" and doc["chunks"] > 1
    assert Path(doc["path"]).parent == tmp_path / "documents"

    found = engine.registry.execute("search_documents", {"query": "avogadro constants?"})
    assert "6.022e23" in found.output and "[chem notes.txt]" in found.output

    assert client.post("/api/documents", data={"file": (io.BytesIO(b"x"), "a.exe")}).status_code == 400
    assert client.post("/api/documents", data={"file": (io.BytesIO(b"junk"), "a.pdf")}).status_code == 400
    assert client.post("/api/documents").status_code == 400
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200
    assert not Path(doc["path"]).exists()
    assert engine.documents.search("avogadro") == []


def test_indexing_in_place_never_deletes_the_users_file(tmp_path: Path) -> None:
    source = tmp_path / "essay.md"
    source.write_text("Photosynthesis happens in chloroplasts.", encoding="utf-8")
    index = DocumentIndex(tmp_path / "k.db")
    first, second = index.add_file(source), index.add_file(source)
    assert first.id != second.id and len(index.list_documents()) == 1
    assert index.search('photosynthesis" OR (')[0].document == "essay.md"
    assert index.remove(second.id) and source.exists()


def test_semantic_search_finds_meaning_and_never_embeds_sensitive(tmp_path: Path) -> None:
    db, sent = tmp_path / "m.db", []
    store = MemoryStore(db_path=db)
    store.upsert("companion", "a brown labrador called Bruno")
    store.upsert("city", "lives in Pune")
    store.upsert("bank pin", "4321", allow_sensitive=True)
    store.embedder = _concept_embedder(db, sent)
    assert store.search("puppy")[0].key == "companion"
    assert not any("4321" in text for text in sent)
    before = len(sent)
    store.search("puppy")
    assert len(sent) == before  # cached

    index = DocumentIndex(tmp_path / "d.db", embedder=_concept_embedder(tmp_path / "d.db"))
    index.add_upload("pets.txt", b"The labrador sleeps all day.")
    assert index.search("puppy")[0].document == "pets.txt"


def test_embedder_failure_is_quiet_and_backs_off(tmp_path: Path) -> None:
    calls = []
    transport = httpx.MockTransport(lambda r: (calls.append(1), httpx.Response(500))[1])
    embedder = Embedder(tmp_path / "e.db", mode="ollama", transport=transport)
    assert embedder.similarities("a", ["b"]) is None
    assert embedder.similarities("a", ["b"]) is None
    assert len(calls) == 1


def test_briefing_combines_sources_and_survives_failures(tmp_path: Path) -> None:
    today = datetime.now().strftime("%Y%m%d")
    ics = f"BEGIN:VCALENDAR\nBEGIN:VEVENT\nDTSTART:{today}T150000\nDTEND:{today}T160000\nSUMMARY:Physics lab\nEND:VEVENT\nEND:VCALENDAR"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cal.example":
            return httpx.Response(200, text=ics)
        return httpx.Response(503)

    settings = {"user_name": "Sam", "city": "Pune", "calendar_url": "https://cal.example/secret.ics"}
    tasks = TaskManager(db_path=tmp_path / "t.db")
    tasks.create_task("Submit essay", due="in 2h")
    service = BriefingService(lambda: settings, tasks, transport=httpx.MockTransport(handler))
    briefing = service.build()
    text = service.as_text(briefing)
    assert "Physics lab at 3:00 PM" in text and "Submit essay" in text
    assert briefing["notes"] == ["Weather is unavailable right now."]
    assert "secret" not in text


def test_scheduled_briefing_runs_once_a_day(engine) -> None:
    engine.config["briefing_time"] = "07:30"
    due = engine.briefing.is_due
    assert not due("", datetime(2027, 3, 1, 7, 29))
    assert due("2027-02-28", datetime(2027, 3, 1, 7, 31))
    assert not due("2027-03-01", datetime(2027, 3, 1, 7, 31))
    assert not due("", datetime(2027, 3, 1, 12, 0))


def test_ai_vision_is_opt_in_and_always_asks(engine, monkeypatch) -> None:
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A code editor."}}]})

    engine.provider = OpenAIProvider(api_key="k", transport=httpx.MockTransport(handler))
    monkeypatch.setattr("friday.tools.extended.capture_screen_jpeg", lambda: b"jpeg")
    args = {"question": "What is open?", "source": "screen"}
    assert engine.registry.execute("look_closely", args).data["requires_confirmation"]
    engine.set_confirmation_callback(lambda _t, _a: True)
    assert "AI vision is off" in engine.registry.execute("look_closely", args).error
    assert sent == []
    engine.config["cloud_vision_enabled"] = True
    assert engine.registry.execute("look_closely", args).output == "A code editor."
    assert sent[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_mcp_server_tools_connect_ask_and_disconnect(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    script = tmp_path / "server.py"
    script.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "app = FastMCP('demo')\n"
        "@app.tool()\ndef shout(text: str) -> str:\n    return text.upper()\n"
        "@app.tool()\ndef wipe() -> str:\n    return 'wiped'\n"
        "app.run()\n",
        encoding="utf-8",
    )
    registry = ToolRegistry()
    manager = McpManager(
        {
            "demo": {"command": sys.executable, "args": [str(script)], "auto_approve": ["shout"]},
            "broken": {"command": "no-such-program-here"},
        },
        registry,
    )
    manager.start()
    deadline = time.monotonic() + 40
    while any(s["status"] == "connecting" for s in manager.status()) and time.monotonic() < deadline:
        time.sleep(0.05)
    states = {s["name"]: s for s in manager.status()}
    assert states["demo"]["status"] == "connected", states
    assert states["broken"]["status"] == "error"
    assert "HELLO" in registry.execute("mcp_demo_shout", {"text": "hello"}).output
    assert registry.execute("mcp_demo_wipe").data["requires_confirmation"]
    manager.stop()
    assert registry.get("mcp_demo_shout") is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows tray")
def test_tray_app_starts_and_quits_cleanly() -> None:
    from friday.desktop import TrayApp

    tray = TrayApp("FRIDAY test", lambda: None)
    thread = threading.Thread(target=tray.run, daemon=True)
    thread.start()
    assert tray.ready.wait(5)
    tray.quit()
    thread.join(5)
    assert not thread.is_alive()
