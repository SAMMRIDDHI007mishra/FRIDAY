"""Core command-processing engine for FRIDAY, combining rules, tools, and bounded LLM reasoning."""

from __future__ import annotations

import logging
import re
import threading
import uuid
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from commands.date_commands import get_date
from commands.greetings import get_greeting
from commands.time_commands import get_time
from config import CONFIG_FILE, DEFAULT_CONFIG, EDITABLE_SETTINGS, load_config, normalize_setting, save_config
from friday.brain.base import ChatMessage, LLMProvider, LLMProviderError
from friday.brain.context import ConversationContext
from friday.brain.embeddings import Embedder
from friday.brain.factory import available_provider_names, create_provider
from friday.brain.prompts import build_system_prompt
from friday.briefing import BriefingService
from friday.core.agent import AgentLoop, AgentRunResult
from friday.events import EventBus
from friday.knowledge import DocumentIndex
from friday.memory.store import DEFAULT_DB_PATH, MemoryStore
from friday.models import EngineResponse
from friday.tasks.manager import TaskManager
from friday.tasks.scheduler import ReminderScheduler
from friday.tools.builtin import build_default_registry
from friday.tools.extended import register_extended_tools
from friday.tools.mcp_client import McpManager
from friday.tools.registry import ConfirmationCallback, ToolRegistry
from memory import MEMORY_FILE

if TYPE_CHECKING:
    from friday.hardware.hal import HardwareAbstractionLayer
    from friday.vision.subsystem import VisionSubsystem

logger = logging.getLogger(__name__)


class FridayEngine:
    """Processes user inputs using an LLMProvider + permissioned tools with honest rule fallback."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: Path = CONFIG_FILE,
        memory_path: Path = MEMORY_FILE,
        provider: LLMProvider | None = None,
        auto_discover_provider: bool = True,
        context_max_messages: int = 20,
        allowed_roots: tuple[Path, ...] | None = None,
        confirmation_callback: ConfirmationCallback | None = None,
        registry: ToolRegistry | None = None,
        memory_store: MemoryStore | None = None,
        max_agent_steps: int = 5,
        vision: VisionSubsystem | None = None,
        hal: HardwareAbstractionLayer | None = None,
        task_manager: TaskManager | None = None,
        event_bus: EventBus | None = None,
        start_scheduler: bool = False,
    ) -> None:
        self.config_path = config_path
        self.memory_path = memory_path
        self.session_id = uuid.uuid4().hex[:12]
        self.event_bus = event_bus or EventBus()

        if config is not None:
            self.config = {**DEFAULT_CONFIG, **config}
        else:
            self.config = load_config(config_path)
            if not config_path.exists():
                save_config(self.config, config_path)

        if allowed_roots is not None:
            self.allowed_roots = allowed_roots
        else:
            extra_paths = [Path(p) for p in self.config.get("allowed_paths", []) if str(p).strip()]
            self.allowed_roots = (Path.cwd(), *extra_paths)

        self.assistant_name: str = str(self.config.get("assistant_name", "FRIDAY"))
        self.user_name: str = str(self.config.get("user_name", "Samriddhi"))
        self.personality: str = str(self.config.get("personality", "friendly"))
        self.vision = vision
        self.hal = hal

        if memory_store is not None:
            self.memory_store = memory_store
        else:
            db_path = DEFAULT_DB_PATH if memory_path == MEMORY_FILE else memory_path.with_suffix(".db")
            memory_enabled = bool(self.config.get("memory_enabled", True))
            self.memory_store = MemoryStore(
                db_path=db_path,
                legacy_json_path=self.memory_path,
                enabled=memory_enabled,
            )

        self.task_manager = task_manager or TaskManager(db_path=self.memory_store.db_path)
        self.scheduler = ReminderScheduler(
            task_manager=self.task_manager,
            event_bus=self.event_bus,
        )

        if provider is not None:
            self.provider: LLMProvider | None = provider
        elif auto_discover_provider:
            self.provider = create_provider(self.config)
        else:
            self.provider = None

        self.last_brain_error: str | None = None
        self.registry = registry or build_default_registry(
            memory_path=self.memory_path,
            memory_store=self.memory_store,
            allowed_roots=self.allowed_roots,
            confirmation_callback=confirmation_callback,
            vision=self.vision,
            hal=self.hal,
            task_manager=self.task_manager,
            event_bus=self.event_bus,
        )
        self.embedder = Embedder(self.memory_store.db_path)
        self.memory_store.embedder = self.embedder
        self.documents = DocumentIndex(self.memory_store.db_path, embedder=self.embedder)
        self.briefing = BriefingService(lambda: self.config, self.task_manager)
        self.scheduler.add_check(self._check_scheduled_briefing)
        register_extended_tools(self)
        self.mcp = McpManager(self.config.get("mcp_servers"), self.registry, self.event_bus)
        if start_scheduler:
            self.scheduler.start()
            self.mcp.start()
        self.max_agent_steps = max_agent_steps
        self.context = ConversationContext(max_messages=context_max_messages)
        self.event_bus.publish(
            "conversation_started",
            "engine",
            {"session_id": self.session_id, "assistant_name": self.assistant_name},
        )

    def shutdown(self) -> None:
        """Gracefully stop background scheduler and attached hardware/vision handles."""
        self.scheduler.stop()
        self.mcp.stop()
        if self.vision is not None and getattr(self.vision, "camera_active", False):
            self.vision.stop_camera()

    def settings(self) -> dict[str, Any]:
        """User-editable preferences. API keys live in .env and are never included."""
        return {key: self.config.get(key, default) for key, default in EDITABLE_SETTINGS.items()}

    def update_settings(self, changes: dict[str, Any]) -> dict[str, Any]:
        """Validate, apply live, and persist editable preferences."""
        clean = {key: normalize_setting(key, value) for key, value in changes.items()}
        self.config.update(clean)
        self.assistant_name = str(self.config["assistant_name"])
        self.user_name = str(self.config["user_name"])
        self.personality = str(self.config["personality"])
        save_config(self.config, self.config_path)
        self.event_bus.publish("settings_updated", "engine", {"keys": sorted(clean)})
        return self.settings()

    def _check_scheduled_briefing(self) -> None:
        if not self.briefing.is_due(str(self.config.get("last_briefing_date", ""))):
            return
        self.config["last_briefing_date"] = datetime.now().date().isoformat()
        save_config(self.config, self.config_path)

        def _announce() -> None:  # Weather and calendar are slow; never hold up reminders for them.
            text = self.briefing.as_text(self.briefing.build())
            self.event_bus.publish("briefing_ready", "scheduler", {"text": text})

        threading.Thread(target=_announce, name="friday-briefing", daemon=True).start()

    def start_new_conversation(self) -> None:
        """Clear short-term context; long-term and episodic memory are kept."""
        self.context.clear()
        self.session_id = uuid.uuid4().hex[:12]
        self.event_bus.publish("conversation_started", "engine", {"session_id": self.session_id})

    def switch_provider(self, provider_name: str, model: str | None = None) -> dict[str, Any]:
        """Switch the active AI brain provider/model live without restarting FRIDAY."""
        choice = provider_name.strip().lower()
        new_provider = create_provider(self.config, preferred_override=choice, model_override=model)
        if choice not in ("none", "offline") and new_provider is None:
            self.last_brain_error = f"Provider '{choice}' is not configured or unreachable."
            return self.brain_status()
        self.provider = new_provider
        self.last_brain_error = None
        status = self.brain_status()
        if self.provider is not None:
            self.verify_brain()
            status = self.brain_status()
        self.event_bus.publish("brain_switched", "engine", {"provider": status["provider"], "model": status["model"]})
        return status

    def list_providers(self) -> list[dict[str, Any]]:
        return available_provider_names(self.config)

    def set_confirmation_callback(self, callback: ConfirmationCallback | None) -> None:
        """Attach or replace the confirmation callback on the underlying ToolRegistry."""
        self.registry.set_confirmation_callback(callback)

    def active_provider_name(self) -> str:
        """Return the active LLM provider name, or 'rules' when offline or disconnected."""
        if self.provider is not None and self.provider.is_available() and self.last_brain_error is None:
            return self.provider.name
        return "rules"

    def brain_status(self) -> dict[str, Any]:
        """Return detailed, truthful AI brain connection and model diagnostics."""
        if self.provider is None:
            return {
                "provider": "rules",
                "configured": False,
                "connected": False,
                "model": "",
                "last_error": "No LLM provider configured (set GEMINI_API_KEY in .env or run Ollama).",
                "notice": None,
                "fallback_active": True,
            }

        info = dict(self.provider.status_info())
        err = self.last_brain_error or info.get("last_error")
        connected = bool(info.get("connected", False)) and err is None
        return {
            "provider": self.provider.name if connected or info.get("configured") else "rules",
            "active_mode": self.provider.name if connected else "rules",
            "configured": bool(info.get("configured", False)),
            "connected": connected,
            "model": str(info.get("model", "")),
            "last_error": err,
            "notice": info.get("notice"),
            "fallback_active": not connected,
        }

    def verify_brain(self) -> tuple[bool, str | None]:
        """Optionally verify remote LLM connectivity on startup without crashing offline."""
        if self.provider is None or not self.provider.is_available():
            return False, "No LLM provider configured."
        if hasattr(self.provider, "verify_connection"):
            ok, err = self.provider.verify_connection()
            self.last_brain_error = None if ok else err
            return ok, err
        return True, None

    def greeting(self) -> str:
        """Return the startup greeting message for the configured assistant name."""
        return get_greeting(self.assistant_name)

    def _strip_assistant_prefix(self, text: str) -> str:
        """Remove leading/trailing '<assistant_name>' addressing tokens case-insensitively."""
        name = re.escape(self.assistant_name)
        stripped = re.sub(
            rf"^(?:(?:hey|ok|okay|hi)[\s,]+)?{name}(?:[\s,.:;!?-]+|$)",
            "",
            text.strip(),
            count=1,
            flags=re.IGNORECASE,
        )
        stripped = re.sub(
            rf"[\s,]+{name}[\s.!?]*$",
            "",
            stripped.strip(),
            count=1,
            flags=re.IGNORECASE,
        )
        return stripped.strip()

    def clean_command(self, command: str) -> str:
        """Normalize user input for deterministic intent matching."""
        cleaned = command.lower().strip()
        cleaned = re.sub(r"[?!.,;]+", " ", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        cleaned = self._strip_assistant_prefix(cleaned).strip()
        return cleaned

    def get_intent(self, command: str) -> str:
        """Identify deterministic command intents for fast tools or offline rule fallback."""
        cleaned = self.clean_command(command)

        if not cleaned:
            return "empty"
        if cleaned in ["hello", "hi", "hey"]:
            return "greeting"
        if cleaned in ["how are you", "how are you doing"]:
            return "status"
        if cleaned in ["name", "what is your name", "who are you"]:
            return "identity"
        if cleaned in ["what is my name", "do you know my name"]:
            return "user_name"
        if cleaned in ["time", "what time is it", "tell me the time", "what is the time"]:
            return "time"
        if cleaned in [
            "date",
            "what is the date",
            "what's the date",
            "whats the date",
            "tell me the date",
            "what day is it",
        ]:
            return "date"
        if cleaned in [
            "system status",
            "battery",
            "check battery",
            "check my battery",
            "check laptop battery",
            "check my laptop battery",
        ]:
            return "system_status"
        if cleaned in [
            "what is running on my computer",
            "what is running",
            "running processes",
            "list running processes",
            "running apps",
        ]:
            return "running_processes"
        if any(
            phrase in cleaned
            for phrase in (
                "what am i holding",
                "what is in my hand",
                "whats in my hand",
                "object in my hand",
                "holding in my hand",
            )
        ):
            return "vision_held"
        if any(
            phrase in cleaned
            for phrase in (
                "facial expression",
                "what is my expression",
                "describe my expression",
                "how do i look",
                "am i smiling",
                "my face look",
            )
        ):
            return "vision_expression"
        if cleaned in [
            "what do you see",
            "what can you see",
            "describe camera",
            "describe the camera",
            "describe what you see",
            "look at the camera",
        ]:
            return "vision_describe"
        if cleaned in [
            "daily summary",
            "summarize my upcoming tasks",
            "summarise my upcoming tasks",
            "what do i have to complete today",
            "what do i have today",
            "my tasks",
            "list tasks",
            "upcoming deadlines",
        ]:
            return "daily_summary"
        if cleaned.startswith("open ") and len(cleaned.split()) == 2:
            return "open_app"
        if cleaned.startswith("calculate "):
            return "calculate"
        if cleaned in ["what can you do", "help", "commands"]:
            return "help"
        if cleaned.startswith("remember"):
            return "remember"
        if cleaned.startswith("what do you remember about "):
            return "recall"
        if cleaned.startswith("forget "):
            return "forget"
        if cleaned in ["thanks", "thank you"]:
            return "thanks"
        if cleaned in ["bye", "goodbye", "quit", "exit"]:
            return "exit"
        return "unknown"

    def _extract_remember_pair(self, raw_command: str) -> tuple[str, str] | None:
        """Extract (normalized_key, original_case_value) from a 'remember' command."""
        trimmed = raw_command.strip().rstrip(".!?")
        trimmed = self._strip_assistant_prefix(trimmed).strip()

        if trimmed.lower().startswith("remember "):
            body = trimmed[len("remember ") :].strip()
        else:
            return None

        parts = re.split(r"\s+is\s+", body, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2:
            return None

        raw_key, raw_value = parts[0].strip(), parts[1].strip()
        normalized_key = raw_key.lower()
        if not normalized_key or not raw_value:
            return None

        return normalized_key, raw_value

    def _build_system_prompt(self, query: str = "") -> str:
        """Construct a lean, relevant system prompt using hybrid memory, tasks, and episodic recall."""
        memories = self.memory_store.retrieve_context(query, limit=8) if query else self.memory_store.as_dict(limit=8, include_sensitive=False)
        if memories:
            self.event_bus.publish("memory_retrieved", "memory", {"count": len(memories), "keys": list(memories.keys())})

        upcoming = self.task_manager.context_lines(limit=8)
        episodes: list[str] = []
        if query and any(kw in query.lower() for kw in ("yesterday", "earlier", "last time", "before", "discuss", "previous", "told you", "said")):
            past = self.memory_store.search_episodes(query, days=30, limit=5)
            episodes = [f"- [{e.created_at[:10]}] {e.role}: {e.content[:200]}" for e in past]

        return build_system_prompt(
            assistant_name=self.assistant_name,
            user_name=self.user_name,
            personality=self.personality,
            memories=memories,
            upcoming_tasks=upcoming,
            recent_episodes=episodes,
        )

    def _record_episode_pair(
        self,
        command: str,
        reply: str,
        *,
        intent: str,
        provider: str,
        tools_used: tuple[str, ...] = (),
    ) -> None:
        self.memory_store.record_episode(self.session_id, "user", command, intent=intent, provider=provider)
        self.memory_store.record_episode(
            self.session_id,
            "assistant",
            reply,
            intent=intent,
            provider=provider,
            tools_used=tools_used,
        )

    def _respond_with_agent(self, command: str, intent_label: str) -> EngineResponse | None:
        """Run the bounded AgentLoop when an LLMProvider is configured."""
        if self.provider is None or not self.provider.is_available():
            return None

        agent = AgentLoop(
            provider=self.provider,
            registry=self.registry,
            max_steps=self.max_agent_steps,
        )
        try:
            run_result = agent.run(
                system_prompt=self._build_system_prompt(query=command),
                history=self.context.get_messages(),
                user_input=command,
            )
        except LLMProviderError as exc:
            self.last_brain_error = str(exc)
            self.event_bus.publish("brain_error", "brain", {"error": self.last_brain_error})
            logger.warning(
                "LLM provider '%s' failed; falling back to rules: %s",
                self.provider.name,
                exc,
            )
            return None

        return self._complete_llm_turn(command, run_result, intent_label)

    def _complete_llm_turn(self, command: str, run_result: AgentRunResult, intent_label: str) -> EngineResponse:
        """Persist and announce a finished LLM turn (shared by blocking and streaming paths)."""
        self.last_brain_error = None
        self.context.add_turn(command, run_result.text)
        model_name = run_result.model or str(getattr(self.provider, "model", ""))
        response = EngineResponse(
            text=run_result.text,
            intent=intent_label,
            provider=run_result.provider,
            model=model_name,
            tools_used=tuple(run_result.tools_used),
        )
        self._record_episode_pair(
            command,
            response.text,
            intent=intent_label,
            provider=response.provider,
            tools_used=response.tools_used,
        )
        self.event_bus.publish(
            "response_generated",
            "brain",
            {
                "text": response.text,
                "intent": intent_label,
                "provider": response.provider,
                "model": model_name,
                "tools_used": list(response.tools_used),
            },
        )
        return response

    # Intents answered by deterministic code; everything else is a conversation for the LLM.
    _DIRECT_INTENTS = frozenset(
        {
            "empty", "exit", "time", "date", "system_status", "running_processes", "vision_describe",
            "vision_held", "vision_expression", "open_app", "calculate", "remember", "recall", "forget",
        }
    )

    @staticmethod
    def _done_event(res: EngineResponse) -> dict[str, Any]:
        return {
            "type": "done",
            "text": res.text,
            "intent": res.intent,
            "provider": res.provider,
            "model": res.model,
            "tools_used": list(res.tools_used),
            "error": res.error,
            "should_exit": res.should_exit,
        }

    def stream_command(self, command: str) -> Iterator[dict[str, Any]]:
        """Yield live 'token' and 'tool' events followed by one 'done' event."""
        intent = self.get_intent(command)
        provider = self.provider
        if intent in self._DIRECT_INTENTS or provider is None or not provider.is_available():
            yield self._done_event(self.process_command(command))
            return

        agent = AgentLoop(provider=provider, registry=self.registry, max_steps=self.max_agent_steps)
        label = "llm" if intent == "unknown" else intent
        try:
            for event in agent.run_stream(
                system_prompt=self._build_system_prompt(query=command),
                history=self.context.get_messages(),
                user_input=command,
            ):
                if isinstance(event, AgentRunResult):
                    yield self._done_event(self._complete_llm_turn(command, event, label))
                else:
                    yield event
        except LLMProviderError as exc:
            self.last_brain_error = str(exc)
            self.event_bus.publish("brain_error", "brain", {"error": self.last_brain_error})
            # Reply from rules only: retrying the model here could repeat tools that already ran.
            yield self._done_event(self._offline_response(command, intent))

    def _record_rule_turn(self, command: str, reply: str, intent: str = "rules", tools_used: tuple[str, ...] = ()) -> None:
        """Keep short-term context and episodic memory updated even for deterministic fast-paths."""
        self.context.add_turn(command, reply)
        self._record_episode_pair(command, reply, intent=intent, provider="rules", tools_used=tools_used)

    def process_command(self, command: str) -> EngineResponse:
        """Process one user command and return a structured EngineResponse."""
        intent = self.get_intent(command)
        logger.debug("Detected intent: %s", intent)

        if intent == "empty":
            return EngineResponse(
                text="Please enter a command, or type 'help' to see available commands.",
                intent=intent,
            )

        if intent == "exit":
            return EngineResponse(
                text="Goodbye. Shutting down.",
                intent=intent,
                should_exit=True,
            )

        # Tool-backed & memory fast-paths (also usable offline)
        if intent == "time":
            reply = f"The current time is {get_time()}"
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "date":
            reply = f"Today's date is {get_date()}"
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "system_status":
            res = self.registry.execute("get_system_status")
            reply = res.output if res.success else (res.error or "Could not check system status.")
            self._record_rule_turn(command, reply)
            return EngineResponse(
                text=reply,
                intent=intent,
                tools_used=("get_system_status",),
            )

        if intent == "running_processes":
            res = self.registry.execute("get_running_processes")
            reply = res.output if res.success else (res.error or "Could not list running processes.")
            self._record_rule_turn(command, reply)
            return EngineResponse(
                text=reply,
                intent=intent,
                tools_used=("get_running_processes",),
            )

        if intent in ("vision_describe", "vision_held", "vision_expression"):
            focus = (
                "held_object"
                if intent == "vision_held"
                else ("expression" if intent == "vision_expression" else "general")
            )
            res = self.registry.execute("describe_camera_view", {"focus": focus})
            reply = res.output if res.success else (res.error or "Camera inspection unavailable.")
            self._record_rule_turn(command, reply, intent=intent, tools_used=("describe_camera_view",))
            return EngineResponse(
                text=reply,
                intent=intent,
                tools_used=("describe_camera_view",),
            )

        if intent == "daily_summary":
            # Prefer conversational synthesis when LLM is online; otherwise deterministic summary
            return self._respond_with_agent(command, intent_label=intent) or self._offline_response(command, intent)

        if intent == "open_app":
            app_name = self.clean_command(command)[len("open ") :].strip()
            if self.registry.get("open_approved_app") is not None:
                res = self.registry.execute("open_approved_app", {"app_name": app_name})
                if res.success:
                    self._record_rule_turn(command, res.output)
                    return EngineResponse(text=res.output, intent=intent, tools_used=("open_approved_app",))
                if res.data.get("cancelled") or res.data.get("requires_confirmation"):
                    return EngineResponse(text=res.error or res.output, intent=intent, tools_used=("open_approved_app",))
            agent_response = self._respond_with_agent(command, intent_label="llm")
            if agent_response is not None:
                return agent_response
            return EngineResponse(
                text=f"Could not open '{app_name}'. Try an allowlisted app like notepad, calculator, or vscode.",
                intent=intent,
            )

        if intent == "calculate":
            raw_expr = self._strip_assistant_prefix(command.strip()).strip()
            expr = raw_expr[len("calculate ") :].strip()
            res = self.registry.execute("calculate", {"expression": expr})
            reply = res.output if res.success else (res.error or "Calculation failed.")
            self._record_rule_turn(command, reply)
            return EngineResponse(
                text=reply,
                intent=intent,
                tools_used=("calculate",),
            )

        if intent == "remember":
            pair = self._extract_remember_pair(command)
            if pair is None:
                agent_response = self._respond_with_agent(command, intent_label="llm")
                if agent_response is not None:
                    return agent_response
                return EngineResponse(
                    text="Please tell me what you want me to remember (e.g., 'remember favorite color is blue').",
                    intent=intent,
                )
            key, value = pair
            try:
                self.memory_store.upsert(key, value)
            except PermissionError as exc:
                return EngineResponse(text=str(exc), intent=intent)
            self.event_bus.publish("memory_updated", "memory", {"action": "upsert", "key": key})
            reply = "I'll remember that."
            self._record_rule_turn(command, reply, intent=intent)
            return EngineResponse(text=reply, intent=intent)

        if intent == "recall":
            key = self.clean_command(command).replace("what do you remember about ", "", 1).strip()
            rec = self.memory_store.get(key)
            if rec is not None:
                reply = f"{key} is {rec.value}."
                self._record_rule_turn(command, reply)
                return EngineResponse(text=reply, intent=intent)
            matches = self.memory_store.search(key, limit=5)
            if matches:
                reply = "\n".join(f"- [{m.category}] {m.key}: {m.value}" for m in matches)
                self._record_rule_turn(command, reply)
                return EngineResponse(text=reply, intent=intent)
            return EngineResponse(text="I don't remember that yet.", intent=intent)

        if intent == "forget":
            key = self.clean_command(command).replace("forget ", "", 1).strip()
            if self.memory_store.delete(key):
                reply = "I have forgotten that."
                self._record_rule_turn(command, reply)
                return EngineResponse(text=reply, intent=intent)
            return EngineResponse(text="I don't have that memory.", intent=intent)

        # Primary AI Brain: route all conversational queries (including greetings, identity, help, open-ended)
        # through the configured LLM provider whenever available!
        llm_label = "llm" if intent == "unknown" else intent
        agent_response = self._respond_with_agent(command, intent_label=llm_label)
        if agent_response is not None:
            return agent_response

        return self._offline_response(command, intent)

    def _offline_response(self, command: str, intent: str) -> EngineResponse:
        """Honest deterministic reply when the LLM is unconfigured or failed."""
        if intent == "daily_summary":
            reply = self.task_manager.format_daily_summary_text()
            self._record_rule_turn(command, reply, intent=intent, tools_used=("daily_summary",))
            return EngineResponse(text=reply, intent=intent, tools_used=("daily_summary",))

        if intent == "identity":
            reply = f"My name is {self.assistant_name}."
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent, error=self.last_brain_error)

        if intent == "user_name":
            reply = f"Your name is {self.user_name}."
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent, error=self.last_brain_error)

        if intent == "help":
            mode = self.active_provider_name()
            help_text = "\n".join(
                [
                    f"{self.assistant_name} can currently:",
                    f"(Brain mode: {mode} | Registered tools: {len(self.registry.list_tools())})",
                    "- Voice input & natural spoken replies (run 'python main.py --voice' or use the Workstation UI)",
                    "- Greet you and hold multi-turn conversations (when an LLM provider is active)",
                    "- Tell you the time and date",
                    "- Check system status, battery, and running processes ('check battery', 'what is running')",
                    "- Calculate math expressions safely ('calculate (12 * 4) + sqrt(16)')",
                    "- Search/read/write permitted files & PDFs and open approved apps with confirmation",
                    "- Inspect webcam faces, gestures, and objects when camera is enabled ('what do you see')",
                    "- Remember, recall, and forget structured facts (plus relevance search)",
                    "- Shut down when asked",
                ]
            )
            return EngineResponse(text=help_text, intent=intent, error=self.last_brain_error)

        if intent == "greeting":
            return EngineResponse(text="Hello! How are you?", intent=intent, error=self.last_brain_error)
        if intent == "status":
            return EngineResponse(
                text="I am functioning perfectly. Thank you for asking.",
                intent=intent,
                error=self.last_brain_error,
            )
        if intent == "thanks":
            return EngineResponse(text="You're welcome.", intent=intent, error=self.last_brain_error)

        if self.last_brain_error:
            return EngineResponse(
                text=(
                    f"My AI brain ({self.provider.name if self.provider else 'LLM'}) failed: "
                    f"{self.last_brain_error}. Running in offline rules fallback."
                ),
                intent=intent,
                provider="rules",
                error=self.last_brain_error,
            )

        return EngineResponse(
            text="I am sorry, I don't understand that yet.",
            intent=intent,
        )
