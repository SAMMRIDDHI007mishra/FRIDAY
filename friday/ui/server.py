"""Flask-based futuristic workstation server wired strictly to real FRIDAY subsystems."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from friday.agents import AgentOrchestrator
from friday.audio import VoiceSubsystem, list_input_devices, list_output_devices
from friday.engine import FridayEngine
from friday.hardware import HardwareAbstractionLayer, list_serial_ports
from friday.proactive import ProactiveMonitor
from friday.tools.os_tools import get_system_status
from friday.vision import VisionSubsystem


def create_workstation_app(
    engine: FridayEngine | None = None,
    vision: VisionSubsystem | None = None,
    hal: HardwareAbstractionLayer | None = None,
    voice: VoiceSubsystem | None = None,
    proactive: ProactiveMonitor | None = None,
) -> Flask:
    """Create the local Flask workstation application for FRIDAY."""
    ui_root = Path(__file__).parent
    app = Flask(
        __name__,
        template_folder=str(ui_root / "templates"),
        static_folder=str(ui_root / "static"),
    )

    active_engine = engine or FridayEngine()
    active_vision = vision or VisionSubsystem()
    active_hal = hal or HardwareAbstractionLayer()
    active_voice = voice or VoiceSubsystem(engine=active_engine)
    active_proactive = proactive or ProactiveMonitor(
        store=active_engine.memory_store,
        registry=active_engine.registry,
        hal=active_hal,
        enabled=False,
    )
    orchestrator = AgentOrchestrator(
        store=active_engine.memory_store,
        registry=active_engine.registry,
        hal=active_hal,
        vision=active_vision,
        provider=active_engine.provider,
    )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            assistant_name=active_engine.assistant_name,
            user_name=active_engine.user_name,
            personality=active_engine.personality,
        )

    @app.post("/api/chat")
    def api_chat():
        payload = request.get_json(silent=True) or {}
        message = str(payload.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400
        res = active_engine.process_command(message)
        return jsonify(
            {
                "text": res.text,
                "intent": res.intent,
                "provider": res.provider,
                "tools_used": list(res.tools_used),
                "should_exit": res.should_exit,
            }
        )

    @app.get("/api/diagnostics")
    def api_diagnostics():
        sys_res = get_system_status()
        alerts = [asdict(a) for a in active_proactive.evaluate_once()]
        return jsonify(
            {
                "assistant_name": active_engine.assistant_name,
                "user_name": active_engine.user_name,
                "personality": active_engine.personality,
                "brain_provider": active_engine.active_provider_name(),
                "system": sys_res.data,
                "system_text": sys_res.output,
                "agents": orchestrator.list_agents(),
                "proactive": active_proactive.status(),
                "alerts": alerts,
            }
        )

    @app.get("/api/tools")
    def api_tools():
        tools = [
            {
                "name": t.name,
                "description": t.description,
                "permission": t.permission.value,
                "timeout_seconds": t.timeout_seconds,
            }
            for t in active_engine.registry.list_tools()
        ]
        history = [asdict(rec) for rec in reversed(active_engine.registry.history())]
        return jsonify({"tools": tools, "history": history})

    @app.get("/api/memory")
    def api_memory_list():
        query = request.args.get("q", "").strip()
        records = (
            active_engine.memory_store.search(query, limit=30)
            if query
            else active_engine.memory_store.list_all(limit=30)
        )
        return jsonify(
            {
                "enabled": active_engine.memory_store.enabled,
                "records": [asdict(r) for r in records],
            }
        )

    @app.post("/api/memory")
    def api_memory_add():
        payload = request.get_json(silent=True) or {}
        key = str(payload.get("key", "")).strip()
        value = str(payload.get("value", "")).strip()
        category = str(payload.get("category", "general")).strip()
        allow_sensitive = bool(payload.get("allow_sensitive", False))
        try:
            rec = active_engine.memory_store.upsert(
                key=key,
                value=value,
                category=category,
                allow_sensitive=allow_sensitive,
            )
            return jsonify({"record": asdict(rec)})
        except (ValueError, PermissionError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.delete("/api/memory/<path:key>")
    def api_memory_delete(key: str):
        deleted = active_engine.memory_store.delete(key)
        return jsonify({"deleted": deleted, "key": key})

    @app.get("/api/voice/status")
    def api_voice_status():
        return jsonify(
            {
                **active_voice.status(),
                "input_devices": [asdict(d) for d in list_input_devices()],
                "output_devices": [asdict(d) for d in list_output_devices()],
            }
        )

    @app.post("/api/voice/interrupt")
    def api_voice_interrupt():
        active_voice.interrupt_speech()
        return jsonify({"status": "interrupted", "is_speaking": active_voice.tts.is_speaking()})

    @app.get("/api/vision/status")
    def api_vision_status():
        return jsonify(active_vision.status())

    @app.post("/api/vision/start")
    def api_vision_start():
        started = active_vision.start_camera()
        status = active_vision.status()
        if not started:
            return jsonify({**status, "error": "Unable to open local webcam."}), 409
        return jsonify(status)

    @app.post("/api/vision/stop")
    def api_vision_stop():
        active_vision.stop_camera()
        return jsonify(active_vision.status())

    @app.get("/api/vision/frame.jpg")
    def api_vision_frame():
        if not active_vision.camera_active:
            return jsonify({"error": "Camera is off."}), 404
        active_vision.capture_and_analyze()
        jpeg = active_vision.get_latest_annotated_jpeg()
        if not jpeg:
            return jsonify({"error": "No frame available."}), 404
        return Response(jpeg, mimetype="image/jpeg")

    @app.get("/api/hardware/status")
    def api_hardware_status():
        return jsonify(
            {
                "estop_active": active_hal.estop_active,
                "devices": active_hal.list_devices(),
                "serial_ports": [asdict(p) for p in list_serial_ports()],
            }
        )

    @app.post("/api/hardware/estop")
    def api_hardware_estop():
        results = active_hal.emergency_stop()
        return jsonify(
            {
                "estop_active": active_hal.estop_active,
                "results": [asdict(r) for r in results],
            }
        )

    @app.post("/api/proactive/toggle")
    def api_proactive_toggle():
        payload = request.get_json(silent=True) or {}
        enabled = bool(payload.get("enabled", False))
        active_proactive.set_enabled(enabled)
        return jsonify(active_proactive.status())

    return app
