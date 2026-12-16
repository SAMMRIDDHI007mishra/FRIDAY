"""Integration tests for FRIDAY's local Flask Workstation UI and REST APIs."""

from pathlib import Path

from friday import FridayEngine
from friday.hardware import HardwareAbstractionLayer
from friday.ui import create_workstation_app
from friday.vision import VisionSubsystem


def test_workstation_ui_endpoints_wire_to_real_subsystems(tmp_path: Path) -> None:
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friendly"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")
    hal = HardwareAbstractionLayer()

    app = create_workstation_app(engine=engine, vision=vision, hal=hal)
    client = app.test_client()

    # Main HTML page loads
    page = client.get("/")
    assert page.status_code == 200
    assert b"FRIDAY WORKSTATION" in page.data

    # Chat endpoint executes real engine logic
    chat = client.post("/api/chat", json={"message": "calculate 10 + 15"})
    assert chat.status_code == 200
    assert "25" in chat.get_json()["text"]

    # Diagnostics and tools reflect real state
    diag = client.get("/api/diagnostics")
    assert diag.status_code == 200
    assert diag.get_json()["brain_provider"] == "rules"

    tools = client.get("/api/tools")
    assert tools.status_code == 200
    assert len(tools.get_json()["tools"]) >= 10
    assert len(tools.get_json()["history"]) >= 1

    # Memory CRUD endpoints work cleanly
    mem_add = client.post("/api/memory", json={"key": "ui_test", "value": "working", "category": "projects"})
    assert mem_add.status_code == 200
    mem_list = client.get("/api/memory?q=ui_test")
    assert len(mem_list.get_json()["records"]) == 1
    mem_del = client.delete("/api/memory/ui_test")
    assert mem_del.get_json()["deleted"] is True

    # Vision defaults to OFF and rejects frame grab while off
    assert client.get("/api/vision/status").get_json()["camera_active"] is False
    assert client.get("/api/vision/frame.jpg").status_code == 404

    # Hardware Emergency Stop latches cleanly
    estop = client.post("/api/hardware/estop")
    assert estop.status_code == 200
    assert estop.get_json()["estop_active"] is True

    # Proactive monitor toggles explicitly
    toggle = client.post("/api/proactive/toggle", json={"enabled": True})
    assert toggle.get_json()["enabled"] is True
