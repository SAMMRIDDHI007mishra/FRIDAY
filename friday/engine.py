"""Core command-processing engine for FRIDAY, combining rules, tools, and bounded LLM reasoning."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from commands.date_commands import get_date
from commands.greetings import get_greeting
from commands.time_commands import get_time
from config import CONFIG_FILE, load_config, save_config
from friday.brain.base import LLMProvider, LLMProviderError
from friday.brain.context import ConversationContext
from friday.brain.factory import create_provider
from friday.brain.prompts import build_system_prompt
from friday.core.agent import AgentLoop
from friday.memory.store import DEFAULT_DB_PATH, MemoryStore
from friday.models import EngineResponse
from friday.tools.builtin import build_default_registry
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
    ) -> None:
        self.config_path = config_path
        self.memory_path = memory_path

        if config is not None:
            self.config = config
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
        )
        self.max_agent_steps = max_agent_steps
        self.context = ConversationContext(max_messages=context_max_messages)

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
        if cleaned in [
            "what do you see",
            "describe camera",
            "describe what you see",
            "look at the camera",
        ]:
            return "vision_describe"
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

    def _build_system_prompt(self) -> str:
        """Construct a system prompt reflecting identity, personality, and stored memories."""
        memories = self.memory_store.as_dict(limit=25, include_sensitive=False)
        return build_system_prompt(
            assistant_name=self.assistant_name,
            user_name=self.user_name,
            personality=self.personality,
            memories=memories,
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
                system_prompt=self._build_system_prompt(),
                history=self.context.get_messages(),
                user_input=command,
            )
        except LLMProviderError as exc:
            self.last_brain_error = str(exc)
            logger.warning(
                "LLM provider '%s' failed; falling back to rules: %s",
                self.provider.name,
                exc,
            )
            return None

        self.last_brain_error = None
        self.context.add_user_message(command)
        self.context.add_assistant_message(run_result.text)
        return EngineResponse(
            text=run_result.text,
            intent=intent_label,
            provider=run_result.provider,
            model=run_result.model or str(getattr(self.provider, "model", "")),
            tools_used=tuple(run_result.tools_used),
        )

    def _record_rule_turn(self, command: str, reply: str) -> None:
        """Keep short-term context updated even when a deterministic rule handles the request."""
        self.context.add_user_message(command)
        self.context.add_assistant_message(reply)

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

        if intent == "vision_describe":
            res = self.registry.execute("describe_camera_view")
            reply = res.output if res.success else (res.error or "Camera inspection unavailable.")
            self._record_rule_turn(command, reply)
            return EngineResponse(
                text=reply,
                intent=intent,
                tools_used=("describe_camera_view",),
            )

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
            reply = "I'll remember that."
            self._record_rule_turn(command, reply)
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

        # Honest fallback when LLM is unconfigured or failed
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
