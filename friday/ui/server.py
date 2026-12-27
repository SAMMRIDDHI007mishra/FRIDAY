"""Flask workstation server wired strictly to real FRIDAY subsystems."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from friday.agents import AgentOrchestrator
from friday.audio import VoiceMode, VoiceSubsystem, list_input_devices, list_output_devices
from friday.engine import FridayEngine
from friday.hardware import (
    HardwareAbstractionLayer,
    HardwareCommandType,
    HardwareDevice,
    SerialTransport,
    list_serial_ports,
)
from friday.models import EngineResponse
from friday.proactive import ProactiveMonitor
from friday.tools.os_tools import get_system_status
from friday.ui.security import ApiError, install_request_guard, json_body, number
from friday.vision import VisionSubsystem, list_available_cameras

logger = logging.getLogger(__name__)


@dataclass
class PendingConfirmation:
    """Thread-safe confirmation request awaiting user decision in the Workstation UI."""

    req_id: str
    source: str
    name: str
    description: str
    arguments: dict[str, Any]
    created_at: str
    event: threading.Event = field(default_factory=threading.Event, repr=False)
    approved: bool = False


class ConfirmationManager:
    """Coordinates interactive tool/hardware permission prompts between worker threads and UI."""

    def __init__(self, timeout_seconds: float = 45.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._pending: dict[str, PendingConfirmation] = {}

    def request_approval(
        self,
        source: str,
        name: str,
        description: str,
        arguments: dict[str, Any],
    ) -> bool:
        req_id = uuid.uuid4().hex[:10]
        item = PendingConfirmation(
            req_id=req_id,
            source=source,
            name=name,
            description=description,
            arguments=dict(arguments),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._pending[req_id] = item

        completed = item.event.wait(timeout=self.timeout_seconds)
        with self._lock:
            self._pending.pop(req_id, None)
        return bool(completed and item.approved)

    def resolve(self, req_id: str, approved: bool) -> bool:
        with self._lock:
            item = self._pending.get(req_id)
            if item is None:
                return False
            item.approved = bool(approved)
            item.event.set()
            return True

    def list_pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "req_id": p.req_id,
                    "source": p.source,
                    "name": p.name,
                    "description": p.description,
                    "arguments": p.arguments,
                    "created_at": p.created_at,
                    "timeout_seconds": self.timeout_seconds,
                }
                for p in self._pending.values()
            ]


def create_workstation_app(
    engine: FridayEngine | None = None,
    vision: VisionSubsystem | None = None,
    hal: HardwareAbstractionLayer | None = None,
    voice: VoiceSubsystem | None = None,
    proactive: ProactiveMonitor | None = None,
    allowed_hosts: tuple[str, ...] = (),
) -> Flask:
    """Create the local Flask workstation application for FRIDAY."""
    ui_root = Path(__file__).parent
    app = Flask(
        __name__,
        template_folder=str(ui_root / "templates"),
        static_folder=str(ui_root / "static"),
    )
    install_request_guard(app, allowed_hosts)

    active_vision = vision or VisionSubsystem()
    active_hal = hal or HardwareAbstractionLayer()
    active_engine = engine or FridayEngine(vision=active_vision, hal=active_hal)
    if getattr(active_vision, "event_bus", None) is None:
        active_vision.event_bus = active_engine.event_bus
    confirmations = ConfirmationManager()

    # Attach UI confirmation gate unless caller provided a custom callback already.
    if active_engine.registry._confirmation_callback is None:  # noqa: SLF001
        active_engine.set_confirmation_callback(
            lambda tool, args: confirmations.request_approval(
                source="tool",
                name=tool.name,
                description=tool.description,
                arguments=args,
            )
        )
    if active_hal._confirmation_callback is None:  # noqa: SLF001
        active_hal.set_confirmation_callback(
            lambda dev, cmd, params: confirmations.request_approval(
                source="hardware",
                name=f"{dev.device_id}:{cmd.value}",
                description=f"Physical command {cmd.value} on {dev.platform} ({dev.endpoint})",
                arguments=params,
            )
        )

    events_lock = threading.Lock()
    events_log: deque[dict[str, Any]] = deque(maxlen=120)
    seq_counter = {"value": 0}

    def _emit_event(
        role: str,
        text: str,
        *,
        intent: str = "",
        provider: str = "",
        tools_used: tuple[str, ...] = (),
        source: str = "voice",
    ) -> None:
        with events_lock:
            seq_counter["value"] += 1
            events_log.append(
                {
                    "seq": seq_counter["value"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "role": role,
                    "text": text,
                    "intent": intent,
                    "provider": provider,
                    "tools_used": list(tools_used),
                    "source": source,
                }
            )

    def _on_voice_transcript(transcript: str, response: EngineResponse | None) -> None:
        _emit_event("user", transcript, source="voice")
        if response is not None:
            _emit_event(
                "assistant",
                response.text,
                intent=response.intent,
                provider=response.provider,
                tools_used=response.tools_used,
                source="voice",
            )

    active_voice = voice or VoiceSubsystem(engine=active_engine, on_transcript=_on_voice_transcript)
    if active_voice.on_transcript is None:
        active_voice.on_transcript = _on_voice_transcript

    active_proactive = proactive or ProactiveMonitor(
        store=active_engine.memory_store,
        registry=active_engine.registry,
        hal=active_hal,
        task_manager=active_engine.task_manager,
        enabled=False,
    )
    # Forward central EventBus reminder notifications to speech when enabled
    def _on_system_event(ev) -> None:
        if ev.event_type == "reminder_triggered":
            msg = f"Reminder: {ev.payload.get('message', '')}"
            _emit_event("assistant", msg, intent="reminder", source="scheduler")
            if active_voice.config.speak_replies:
                active_voice.speak_reply(msg, blocking=False)

        elif ev.event_type == "briefing_ready":
            text = str(ev.payload.get("text", ""))
            _emit_event("assistant", text, intent="briefing", source="scheduler")
            active_voice.speak_reply(text, blocking=False)

    active_engine.event_bus.subscribe("reminder_triggered", _on_system_event)
    active_engine.event_bus.subscribe("briefing_ready", _on_system_event)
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
        payload = json_body()
        message = str(payload.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400
        speak = payload.get("speak")
        active_voice.interrupt_speech()
        res = active_engine.process_command(message)
        if speak is True or (speak is None and active_voice.config.speak_replies):
            active_voice.speak_reply(res.text, blocking=False)
        return jsonify(
            {
                "text": res.text,
                "intent": res.intent,
                "provider": res.provider,
                "model": res.model,
                "error": res.error,
                "tools_used": list(res.tools_used),
                "should_exit": res.should_exit,
            }
        )

    @app.post("/api/chat/stream")
    def api_chat_stream():
        payload = json_body()
        message = str(payload.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Message cannot be empty."}), 400
        speak = payload.get("speak")
        active_voice.interrupt_speech()

        def _gen():
            speaker = active_voice.start_reply() if speak is not False else None
            spoke_tokens = False
            try:
                for item in active_engine.stream_command(message):
                    if speaker is not None:
                        if item["type"] == "token":
                            speaker.feed(item["token"])
                            spoke_tokens = True
                        elif item["type"] == "tool":
                            speaker.flush()
                        elif item["type"] == "done":
                            if not spoke_tokens or item.get("error"):
                                speaker.feed(str(item.get("text", "")))
                            speaker.flush()
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            except Exception:  # noqa: BLE001 - headers are sent, so report the failure in-band
                logger.exception("Chat stream failed")
                failure = {"type": "error", "error": "The reply stopped unexpectedly. Try again."}
                yield f"data: {json.dumps(failure)}\n\n"

        return Response(
            stream_with_context(_gen()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/events")
    def api_events():
        since = request.args.get("since", default=0, type=int)
        bus_since = request.args.get("bus_since", default=0, type=int)
        with events_lock:
            new_events = [e for e in events_log if e["seq"] > since]
            latest_seq = seq_counter["value"]
        sys_events = [e.to_dict() for e in active_engine.event_bus.since(bus_since, limit=40)]
        return jsonify(
            {
                "latest_seq": latest_seq,
                "latest_bus_seq": active_engine.event_bus.latest_seq,
                "events": new_events,
                "system_events": sys_events,
                "voice": active_voice.status(),
                "confirmations": confirmations.list_pending(),
            }
        )

    @app.get("/api/live")
    def api_live():
        """Push state changes to the UI over one SSE connection instead of being polled."""
        since = request.args.get("since", default=0, type=int)
        bus_since = request.args.get("bus_since", default=0, type=int)

        def _gen():
            seq, bus_seq = since, bus_since
            previous: dict[str, Any] = {}
            last_sent = time.monotonic()
            yield "retry: 1500\n\n"
            while True:
                voice_state = active_voice.status()
                voice_state.pop("voices", None)
                snapshot: dict[str, Any] = {
                    "voice": voice_state,
                    "confirmations": confirmations.list_pending(),
                    "vision": {
                        "camera_active": active_vision.camera_active,
                        "last_summary": active_vision.status()["last_summary"],
                    },
                    "estop_active": active_hal.estop_active,
                }
                update = {k: v for k, v in snapshot.items() if previous.get(k) != v}
                previous = snapshot
                with events_lock:
                    fresh = [e for e in events_log if e["seq"] > seq]
                system = [e.to_dict() for e in active_engine.event_bus.since(bus_seq, limit=40)]
                if fresh:
                    seq = fresh[-1]["seq"]
                    update["events"] = fresh
                if system:
                    bus_seq = system[-1]["seq"]
                    update["system_events"] = system
                if update:
                    update["latest_seq"], update["latest_bus_seq"] = seq, bus_seq
                    yield f"data: {json.dumps(update, ensure_ascii=False, default=str)}\n\n"
                    last_sent = time.monotonic()
                elif time.monotonic() - last_sent > 15:
                    yield ": keep-alive\n\n"  # also how a closed tab is noticed
                    last_sent = time.monotonic()
                busy = voice_state["mic_active"] or voice_state["ptt_active"]
                time.sleep(0.06 if busy else 0.2)

        return Response(_gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/conversation")
    def api_conversation():
        """Current conversation plus stream cursors, so a reload resumes without gaps or repeats."""
        with events_lock:
            latest = seq_counter["value"]
        return jsonify(
            {
                "messages": [
                    {"role": m.role, "text": m.content}
                    for m in active_engine.context.get_messages()
                    if m.role in ("user", "assistant")
                ],
                "latest_seq": latest,
                "latest_bus_seq": active_engine.event_bus.latest_seq,
            }
        )

    @app.delete("/api/conversation")
    def api_conversation_clear():
        active_voice.interrupt_speech()
        active_engine.start_new_conversation()
        return jsonify({"cleared": True})

    @app.get("/api/briefing")
    def api_briefing():
        briefing = active_engine.briefing.build()
        return jsonify({**briefing, "text": active_engine.briefing.as_text(briefing)})

    @app.get("/api/documents")
    def api_documents_list():
        return jsonify({"documents": [asdict(d) for d in active_engine.documents.list_documents()]})

    @app.post("/api/documents")
    def api_documents_add():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            raise ApiError("Choose a file to add.")
        try:
            rec = active_engine.documents.add_upload(upload.filename, upload.read())
        except ValueError as exc:
            raise ApiError(str(exc)) from exc
        active_engine.event_bus.publish("documents_updated", "ui", {"id": rec.id})
        return jsonify({"document": asdict(rec)})

    @app.delete("/api/documents/<int:document_id>")
    def api_documents_delete(document_id: int):
        if not active_engine.documents.remove(document_id):
            raise ApiError("Document not found.", 404)
        return jsonify({"deleted": True, "id": document_id})

    @app.get("/api/integrations")
    def api_integrations():
        return jsonify({"mcp": active_engine.mcp.status()})

    @app.get("/api/settings")
    def api_settings():
        return jsonify(active_engine.settings())

    @app.post("/api/settings")
    def api_settings_update():
        try:
            return jsonify(active_engine.update_settings(json_body()))
        except ValueError as exc:
            raise ApiError(str(exc)) from exc

    @app.get("/api/brain/status")
    def api_brain_status():
        return jsonify(
            {
                "active": active_engine.brain_status(),
                "providers": active_engine.list_providers(),
            }
        )

    @app.post("/api/brain/switch")
    def api_brain_switch():
        payload = json_body()
        provider_name = str(payload.get("provider", "auto")).strip().lower()
        model = str(payload.get("model", "")).strip() or None
        status = active_engine.switch_provider(provider_name, model=model)
        orchestrator.provider = active_engine.provider
        return jsonify({"active": status, "providers": active_engine.list_providers()})

    @app.get("/api/tasks")
    def api_tasks_list():
        status_filter = request.args.get("status", "pending").strip().lower()
        items = active_engine.task_manager.list_tasks(status=status_filter, limit=50)
        return jsonify({"tasks": [asdict(t) for t in items]})

    @app.post("/api/tasks")
    def api_tasks_create():
        payload = json_body()
        try:
            rec = active_engine.task_manager.create_task(
                title=str(payload.get("title", "")),
                description=str(payload.get("description", "")),
                category=str(payload.get("category", "general")),
                priority=str(payload.get("priority", "medium")),
                due=str(payload.get("due", "")).strip() or None,
                recurrence=str(payload.get("recurrence", "none")),
            )
            active_engine.event_bus.publish("task_updated", "ui", {"action": "created", "id": rec.id})
            return jsonify({"task": asdict(rec)})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/tasks/<int:task_id>/complete")
    def api_tasks_complete(task_id: int):
        rec = active_engine.task_manager.complete_task(task_id)
        if rec is None:
            return jsonify({"error": "Task not found."}), 404
        active_engine.event_bus.publish("task_updated", "ui", {"action": "completed", "id": task_id})
        return jsonify({"task": asdict(rec)})

    @app.delete("/api/tasks/<int:task_id>")
    def api_tasks_delete(task_id: int):
        ok = active_engine.task_manager.delete_task(task_id)
        return jsonify({"deleted": ok, "id": task_id})

    @app.get("/api/reminders")
    def api_reminders_list():
        status_filter = request.args.get("status", "active").strip().lower()
        items = active_engine.task_manager.list_reminders(status=status_filter, limit=50)
        return jsonify({"reminders": [asdict(r) for r in items]})

    @app.post("/api/reminders")
    def api_reminders_create():
        payload = json_body()
        try:
            rec = active_engine.task_manager.create_reminder(
                message=str(payload.get("message", "")),
                when=str(payload.get("when", "")),
                recurrence=str(payload.get("recurrence", "none")),
            )
            active_engine.event_bus.publish("task_updated", "ui", {"action": "reminder_created", "id": rec.id})
            return jsonify({"reminder": asdict(rec)})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/reminders/<int:reminder_id>/snooze")
    def api_reminders_snooze(reminder_id: int):
        payload = json_body()
        minutes = number(payload, "minutes", 30, low=1, high=60 * 24 * 30)
        rec = active_engine.task_manager.snooze_reminder(reminder_id, minutes=minutes)
        if rec is None:
            return jsonify({"error": "Reminder not found."}), 404
        return jsonify({"reminder": asdict(rec)})

    @app.post("/api/reminders/<int:reminder_id>/dismiss")
    def api_reminders_dismiss(reminder_id: int):
        ok = active_engine.task_manager.dismiss_reminder(reminder_id)
        return jsonify({"dismissed": ok, "id": reminder_id})

    @app.get("/api/summary/daily")
    def api_daily_summary():
        return jsonify({"summary_text": active_engine.task_manager.format_daily_summary_text()})

    @app.get("/api/memory/episodes")
    def api_memory_episodes():
        query = request.args.get("q", "").strip()
        days = request.args.get("days", default=30, type=int)
        eps = active_engine.memory_store.search_episodes(query, days=days if days > 0 else None, limit=20)
        return jsonify({"episodes": [asdict(e) for e in eps]})

    @app.get("/api/memory/stats")
    def api_memory_stats():
        return jsonify(active_engine.memory_store.stats())

    @app.post("/api/memory/consolidate")
    def api_memory_consolidate():
        return jsonify(active_engine.memory_store.consolidate())

    @app.get("/api/confirmations")
    def api_confirmations_list():
        return jsonify({"pending": confirmations.list_pending()})

    @app.post("/api/confirmations/<req_id>")
    def api_confirmations_resolve(req_id: str):
        payload = json_body()
        approved = bool(payload.get("approved", False))
        ok = confirmations.resolve(req_id, approved=approved)
        if not ok:
            return jsonify({"error": "Confirmation request expired or not found."}), 404
        return jsonify({"req_id": req_id, "approved": approved})

    @app.get("/api/diagnostics")
    def api_diagnostics():
        sys_res = get_system_status()
        alerts = [asdict(a) for a in active_proactive.evaluate_once()]
        b_status = active_engine.brain_status()
        mem_stats = active_engine.memory_store.stats()
        task_summary = active_engine.task_manager.daily_summary()
        return jsonify(
            {
                "assistant_name": active_engine.assistant_name,
                "user_name": active_engine.user_name,
                "personality": active_engine.personality,
                "brain": b_status,
                "brain_provider": active_engine.active_provider_name(),
                "brain_connected": b_status["connected"],
                "brain_model": b_status["model"],
                "brain_error": b_status["last_error"],
                "conversation_turns": len(active_engine.context),
                "memory_enabled": active_engine.memory_store.enabled,
                "memory_count": mem_stats["memory_count"],
                "episode_count": mem_stats["episode_count"],
                "pending_tasks_count": task_summary["pending_count"],
                "overdue_tasks_count": task_summary["overdue_count"],
                "active_reminders_count": task_summary["active_reminders_count"],
                "voice": active_voice.status(),
                "vision": active_vision.status(),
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
        category = request.args.get("category", "").strip() or None
        records = (
            active_engine.memory_store.search(query, limit=30)
            if query
            else active_engine.memory_store.list_all(category=category, limit=30)
        )
        return jsonify(
            {
                "enabled": active_engine.memory_store.enabled,
                "records": [asdict(r) for r in records],
            }
        )

    @app.post("/api/memory")
    def api_memory_add():
        payload = json_body()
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

    @app.post("/api/voice/mode")
    def api_voice_mode():
        payload = json_body()
        raw_mode = str(payload.get("mode", "off")).strip().lower()
        try:
            mode = VoiceMode(raw_mode)
        except ValueError:
            return jsonify({"error": f"Unsupported voice mode '{raw_mode}'."}), 400
        active_voice.start_listening(mode)
        return jsonify(active_voice.status())

    @app.post("/api/voice/ptt/start")
    def api_voice_ptt_start():
        started = active_voice.start_ptt_recording()
        status = active_voice.status()
        if not started:
            return jsonify({**status, "error": status.get("last_error") or "Microphone unavailable."}), 409
        return jsonify(status)

    @app.post("/api/voice/ptt/stop")
    def api_voice_ptt_stop():
        transcript, response = active_voice.stop_ptt_recording(speak_reply=True)
        return jsonify(
            {
                "transcript": transcript,
                "response": (
                    {
                        "text": response.text,
                        "intent": response.intent,
                        "provider": response.provider,
                        "tools_used": list(response.tools_used),
                    }
                    if response is not None
                    else None
                ),
                "voice": active_voice.status(),
            }
        )

    @app.post("/api/voice/config")
    def api_voice_config():
        payload = json_body()
        active_voice.configure(
            speech_rate=number(payload, "speech_rate"),
            volume=number(payload, "volume", kind=float),
            energy_threshold=number(payload, "energy_threshold", kind=float),
            speak_replies=bool(payload["speak_replies"]) if "speak_replies" in payload else None,
            wake_word=str(payload["wake_word"]) if payload.get("wake_word") else None,
            voice_id=str(payload["voice_id"]) if payload.get("voice_id") else None,
            input_device_index=number(payload, "input_device_index"),
            output_device_index=number(payload, "output_device_index"),
            update_input_device="input_device_index" in payload,
            update_output_device="output_device_index" in payload,
        )
        return jsonify(active_voice.status())

    @app.post("/api/voice/interrupt")
    def api_voice_interrupt():
        active_voice.interrupt_speech()
        return jsonify({"status": "interrupted", "is_speaking": active_voice.tts.is_speaking()})

    @app.get("/api/vision/status")
    def api_vision_status():
        include_cameras = request.args.get("probe", "0") == "1"
        payload = dict(active_vision.status())
        if include_cameras:
            payload["available_cameras"] = list_available_cameras()
        return jsonify(payload)

    @app.post("/api/vision/start")
    def api_vision_start():
        payload = json_body()
        cam_idx = number(payload, "camera_index", 0, low=0, high=16)
        started = active_vision.start_camera(camera_index=cam_idx)
        status = active_vision.status()
        if not started:
            return jsonify({**status, "error": f"Unable to open local webcam {cam_idx}."}), 409
        return jsonify(status)

    @app.post("/api/vision/stop")
    def api_vision_stop():
        active_vision.stop_camera()
        return jsonify(active_vision.status())

    @app.post("/api/vision/describe")
    def api_vision_describe():
        if not active_vision.camera_active:
            return jsonify({"error": "Camera is off. Enable camera first."}), 409
        payload = json_body()
        focus = str(payload.get("focus", "general")).strip().lower()
        prompt_map = {
            "held_object": "what am i holding",
            "expression": "describe my facial expression",
            "general": "what can you see",
        }
        res = active_engine.process_command(prompt_map.get(focus, "what can you see"))
        if active_voice.config.speak_replies:
            active_voice.speak_reply(res.text, blocking=False)
        _emit_event("assistant", res.text, intent=res.intent, provider=res.provider, tools_used=res.tools_used, source="vision")
        return jsonify({"text": res.text, "vision": active_vision.status()})

    @app.get("/api/vision/frame.jpg")
    def api_vision_frame():
        if not active_vision.camera_active:
            return jsonify({"error": "Camera is off."}), 404
        _, jpeg = active_vision.view_frame()
        if not jpeg:  # First view after enabling: the background worker has no frame yet.
            active_vision.capture_and_analyze()
            _, jpeg = active_vision.view_frame()
        if not jpeg:
            return jsonify({"error": "No frame available."}), 404
        return Response(jpeg, mimetype="image/jpeg")

    @app.get("/api/vision/stream")
    def api_vision_stream():
        if not active_vision.camera_active:
            return jsonify({"error": "Camera is off."}), 404

        def _gen():
            sent = -1
            while active_vision.camera_active:
                seq, jpeg = active_vision.view_frame()
                if jpeg and seq != sent:
                    sent = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.05)

        return Response(
            _gen(), mimetype="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/hardware/status")
    def api_hardware_status():
        return jsonify(
            {
                "estop_active": active_hal.estop_active,
                "devices": active_hal.list_devices(),
                "serial_ports": [asdict(p) for p in list_serial_ports()],
            }
        )

    @app.post("/api/hardware/connect")
    def api_hardware_connect():
        payload = json_body()
        port = str(payload.get("port", "")).strip()
        device_id = str(payload.get("device_id", "friday_node")).strip() or "friday_node"
        platform = str(payload.get("platform", "arduino_uno")).strip() or "arduino_uno"
        baudrate = number(payload, "baudrate", 115200, low=300, high=4_000_000)
        if not port:
            return jsonify({"error": "Serial port is required (e.g., COM3)."}), 400
        transport = SerialTransport(port=port, baudrate=baudrate)
        try:
            transport.connect()
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"Failed to open {port}: {exc}"}), 409
        dev = HardwareDevice(
            device_id=device_id,
            platform=platform,
            transport_type="serial",
            endpoint=port,
            capabilities=tuple(HardwareCommandType),
        )
        active_hal.unregister_device(device_id)  # Release the old port if this ID is being reused.
        active_hal.register_device(dev, transport)
        return jsonify({"connected": True, "devices": active_hal.list_devices()})

    @app.post("/api/hardware/disconnect")
    def api_hardware_disconnect():
        payload = json_body()
        device_id = str(payload.get("device_id", "")).strip()
        if not active_hal.unregister_device(device_id):
            return jsonify({"error": f"Device '{device_id}' not found."}), 404
        return jsonify({"disconnected": True, "devices": active_hal.list_devices()})

    @app.post("/api/hardware/command")
    def api_hardware_command():
        payload = json_body()
        device_id = str(payload.get("device_id", "")).strip()
        command = str(payload.get("command", "PING")).strip().upper()
        params = payload.get("params") or {}
        if not isinstance(params, dict):
            raise ApiError("'params' must be an object.")
        resp = active_hal.execute(device_id=device_id, command=command, params=params)
        status_code = 200 if resp.success else 400
        return jsonify(asdict(resp)), status_code

    @app.post("/api/hardware/estop")
    def api_hardware_estop():
        results = active_hal.emergency_stop()
        return jsonify(
            {
                "estop_active": active_hal.estop_active,
                "results": [asdict(r) for r in results],
            }
        )

    @app.post("/api/hardware/estop/clear")
    def api_hardware_estop_clear():
        active_hal.clear_emergency_stop()
        return jsonify({"estop_active": active_hal.estop_active})

    @app.post("/api/proactive/toggle")
    def api_proactive_toggle():
        payload = json_body()
        enabled = bool(payload.get("enabled", False))
        active_proactive.set_enabled(enabled)
        return jsonify(active_proactive.status())

    return app
