"""Tests for Multi-Agent Orchestrator and Opt-In ProactiveMonitor."""

from pathlib import Path

from friday.agents import AgentOrchestrator, AgentTask
from friday.hardware import HardwareAbstractionLayer
from friday.memory import MemoryStore
from friday.proactive import ProactiveMonitor
from friday.tools import build_default_registry
from friday.vision import VisionSubsystem


def test_orchestrator_dispatches_agents_and_verifies(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")
    store.upsert("capstone goal", "Build modular FRIDAY", category="tasks")
    registry = build_default_registry(memory_store=store, allowed_roots=(tmp_path,))
    hal = HardwareAbstractionLayer()
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")

    orchestrator = AgentOrchestrator(
        store=store,
        registry=registry,
        hal=hal,
        vision=vision,
        provider=None,
    )

    outcome = orchestrator.dispatch(
        [
            AgentTask(role="memory", instruction="capstone"),
            AgentTask(role="productivity", instruction="check tasks and system"),
        ]
    )

    assert outcome["verified"] is True
    assert len(outcome["results"]) == 2
    assert "Build modular FRIDAY" in outcome["results"][0].summary
    assert "CPU Usage:" in outcome["results"][1].summary


def test_orchestrator_flags_disabled_camera_in_verification(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")
    registry = build_default_registry(memory_store=store, allowed_roots=(tmp_path,))
    hal = HardwareAbstractionLayer()
    vision = VisionSubsystem(models_dir=tmp_path / "no_models")

    orchestrator = AgentOrchestrator(store=store, registry=registry, hal=hal, vision=vision)
    outcome = orchestrator.dispatch([AgentTask(role="vision", instruction="check desk")])

    assert outcome["verified"] is False
    assert outcome["results"][0].success is False


def test_proactive_monitor_is_opt_in_and_reports_real_state(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")
    store.upsert("finish lab", "Submit CS assignment", category="tasks")
    registry = build_default_registry(memory_store=store, allowed_roots=(tmp_path,))
    hal = HardwareAbstractionLayer()
    hal.emergency_stop()

    monitor = ProactiveMonitor(store=store, registry=registry, hal=hal, enabled=False)
    # Disabled by default -> emits nothing
    assert monitor.evaluate_once() == []

    # Opt-in -> reports pending task and ESTOP latch
    monitor.set_enabled(True)
    alerts = monitor.evaluate_once()
    rules = {a.rule for a in alerts}
    assert "pending_tasks" in rules
    assert "hardware_estop" in rules
