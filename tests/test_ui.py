"""Integration tests for FRIDAY's local Flask Workstation UI and REST APIs."""

from pathlib import Path

from friday import FridayEngine
from friday.audio import TTSBackend, VoiceConfig, VoiceSubsystem
from friday.hardware import HardwareAbstractionLayer
from friday.ui import create_workstation_app
from friday.vision import VisionSubsystem


class SilentTestTTS(TTSBackend):
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, blocking: bool = False) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        pass

    def is_speaking(self) -> bool:
        return False

    def set_rate(self, words_per_minute: int) -> None:
        pass

    def set_voice(self, voice_id: str) -> None:
        pass


def test_workstation_ui_endpoints_wire_to_real_subsystems(tmp_path: Path) -> None:
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")
    hal = HardwareAbstractionLayer()
    voice = VoiceSubsystem(
        engine=engine,
        tts=SilentTestTTS(),
        config=VoiceConfig(speak_replies=False),
    )

    app = create_workstation_app(engine=engine, vision=vision, hal=hal, voice=voice)
    client = app.test_client()

    # Main HTML page loads
    page = client.get("/")
    assert page.status_code == 200
    assert b"FRIDAY" in page.data
    assert b"chat-log" in page.data
    assert b"settings-drawer" in page.data

    # Chat endpoint executes real engine logic
    chat = client.post("/api/chat", json={"message": "calculate 10 + 15", "speak": False})
    assert chat.status_code == 200
    assert "25" in chat.get_json()["text"]

    # Diagnostics and tools reflect real state
    diag = client.get("/api/diagnostics")
    assert diag.status_code == 200
    assert diag.get_json()["brain_provider"] == "rules"

    tools = client.get("/api/tools")
    assert tools.status_code == 200
    assert len(tools.get_json()["tools"]) >= 15
    assert len(tools.get_json()["history"]) >= 1

    # Voice config & events endpoint work
    vcfg = client.post("/api/voice/config", json={"speech_rate": 200, "speak_replies": False})
    assert vcfg.status_code == 200
    assert vcfg.get_json()["speech_rate"] == 200
    ev = client.get("/api/events?since=0")
    assert ev.status_code == 200
    assert "voice" in ev.get_json()

    # Memory CRUD endpoints work cleanly
    mem_add = client.post("/api/memory", json={"key": "ui_test", "value": "working", "category": "projects"})
    assert mem_add.status_code == 200
    mem_list = client.get("/api/memory?q=ui_test")
    assert len(mem_list.get_json()["records"]) == 1
    mem_del = client.delete("/api/memory/ui_test")
    assert mem_del.get_json()["deleted"] is True

    # Vision defaults to OFF and rejects frame grab & describe while off
    assert client.get("/api/vision/status").get_json()["camera_active"] is False
    assert client.get("/api/vision/frame.jpg").status_code == 404
    assert client.post("/api/vision/describe").status_code == 409

    # Hardware Emergency Stop latches & clears cleanly
    estop = client.post("/api/hardware/estop")
    assert estop.status_code == 200
    assert estop.get_json()["estop_active"] is True
    cleared = client.post("/api/hardware/estop/clear")
    assert cleared.status_code == 200
    assert cleared.get_json()["estop_active"] is False

    # Proactive monitor toggles explicitly
    toggle = client.post("/api/proactive/toggle", json={"enabled": True})
    assert toggle.get_json()["enabled"] is True


def test_workstation_interactive_confirmation_flow(tmp_path: Path) -> None:
    import threading
    import time

    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        allowed_roots=(tmp_path,),
        auto_discover_provider=False,
    )
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")
    hal = HardwareAbstractionLayer()
    voice = VoiceSubsystem(engine=engine, tts=SilentTestTTS(), config=VoiceConfig(speak_replies=False))
    app = create_workstation_app(engine=engine, vision=vision, hal=hal, voice=voice)
    client = app.test_client()

    result_holder: dict[str, object] = {}

    def _run_tool() -> None:
        result_holder["res"] = engine.registry.execute(
            "write_text_file",
            {"file_path": "note.txt", "content": "confirmed write"},
        )

    t = threading.Thread(target=_run_tool)
    t.start()

    pending = []
    for _ in range(30):
        pending = client.get("/api/confirmations").get_json()["pending"]
        if pending:
            break
        time.sleep(0.02)

    assert len(pending) == 1
    req_id = pending[0]["req_id"]
    resp = client.post(f"/api/confirmations/{req_id}", json={"approved": True})
    assert resp.status_code == 200
    t.join(timeout=2)

    res = result_holder["res"]
    assert res.success is True
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "confirmed write"
