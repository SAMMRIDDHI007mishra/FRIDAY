"""Core command-processing engine for FRIDAY, combining deterministic rules and LLM reasoning."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from commands.date_commands import get_date
from commands.greetings import get_greeting
from commands.time_commands import get_time
from config import CONFIG_FILE, load_config, save_config
from friday.brain.base import ChatMessage, LLMProvider, LLMProviderError
from friday.brain.context import ConversationContext
from friday.brain.factory import create_provider
from friday.brain.prompts import build_system_prompt
from friday.models import EngineResponse
from memory import MEMORY_FILE, forget, load_memory, recall, remember

logger = logging.getLogger(__name__)


class FridayEngine:
    """Processes user inputs using an optional LLMProvider with offline rule-based fallback."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: Path = CONFIG_FILE,
        memory_path: Path = MEMORY_FILE,
        provider: LLMProvider | None = None,
        auto_discover_provider: bool = True,
        context_max_messages: int = 20,
    ) -> None:
        self.config_path = config_path
        self.memory_path = memory_path

        if config is not None:
            self.config = config
        else:
            self.config = load_config(config_path)
            if not config_path.exists():
                save_config(self.config, config_path)

        self.assistant_name: str = str(self.config.get("assistant_name", "FRIDAY"))
        self.user_name: str = str(self.config.get("user_name", "Samriddhi"))
        self.personality: str = str(self.config.get("personality", "friendly"))

        if provider is not None:
            self.provider: LLMProvider | None = provider
        elif auto_discover_provider:
            self.provider = create_provider(self.config)
        else:
            self.provider = None

        self.context = ConversationContext(max_messages=context_max_messages)

    def active_provider_name(self) -> str:
        """Return the active LLM provider name, or 'rules' when running offline."""
        if self.provider is not None and self.provider.is_available():
            return self.provider.name
        return "rules"

    def greeting(self) -> str:
        """Return the startup greeting message for the configured assistant name."""
        return get_greeting(self.assistant_name)

    def _strip_assistant_prefix(self, text: str) -> str:
        """Remove a leading '<assistant_name> ' prefix case-insensitively."""
        prefix = f"{self.assistant_name.lower()} "
        if text.lower().startswith(prefix):
            return text[len(prefix) :]
        return text

    def clean_command(self, command: str) -> str:
        """Normalize user input for deterministic intent matching."""
        cleaned = command.lower().strip()
        cleaned = cleaned.replace("?", "").replace("!", "").replace(".", "")
        cleaned = self._strip_assistant_prefix(cleaned).strip()
        return cleaned

    def get_intent(self, command: str) -> str:
        """Identify the user's intent from normalized command text."""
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
        if cleaned in ["time", "what time is it", "tell me the time"]:
            return "time"
        if cleaned in [
            "date",
            "what is the date",
            "what's the date",
            "tell me the date",
            "what day is it",
        ]:
            return "date"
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
        memories = load_memory(self.memory_path)
        return build_system_prompt(
            assistant_name=self.assistant_name,
            user_name=self.user_name,
            personality=self.personality,
            memories=memories,
        )

    def _respond_with_llm(self, command: str, intent_label: str) -> EngineResponse | None:
        """Send user input to the configured LLMProvider, returning None on unavailability or error."""
        if self.provider is None or not self.provider.is_available():
            return None

        pending_user = ChatMessage(role="user", content=command)
        messages = [
            *self.context.get_messages(system_prompt=self._build_system_prompt()),
            pending_user,
        ]

        try:
            brain_response = self.provider.generate(messages)
        except LLMProviderError as exc:
            logger.warning("LLM provider '%s' failed; falling back to rules: %s", self.provider.name, exc)
            return None

        reply_text = brain_response.text or "I didn't receive a response from my language model."
        self.context.add_user_message(command)
        self.context.add_assistant_message(reply_text)
        return EngineResponse(
            text=reply_text,
            intent=intent_label,
            provider=brain_response.provider or self.provider.name,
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

        if intent == "identity":
            reply = f"My name is {self.assistant_name}."
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "user_name":
            reply = f"Your name is {self.user_name}."
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "time":
            reply = f"The current time is {get_time()}"
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "date":
            reply = f"Today's date is {get_date()}"
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "help":
            mode = self.active_provider_name()
            help_text = "\n".join(
                [
                    f"{self.assistant_name} can currently:",
                    f"(Brain mode: {mode})",
                    "- Greet you and hold natural conversations (when an LLM provider is active)",
                    "- Tell you the time",
                    "- Tell you the date",
                    "- Tell you your name and identity",
                    "- Remember, recall, and forget facts (e.g., 'remember favorite color is blue')",
                    "- Shut down when asked",
                ]
            )
            return EngineResponse(text=help_text, intent=intent)

        if intent == "remember":
            pair = self._extract_remember_pair(command)
            if pair is None:
                return EngineResponse(
                    text="Please tell me what you want me to remember (e.g., 'remember favorite color is blue').",
                    intent=intent,
                )
            key, value = pair
            remember(key, value, memory_path=self.memory_path)
            reply = "I'll remember that."
            self._record_rule_turn(command, reply)
            return EngineResponse(text=reply, intent=intent)

        if intent == "recall":
            key = self.clean_command(command).replace("what do you remember about ", "", 1).strip()
            value = recall(key, memory_path=self.memory_path)
            if value is not None:
                reply = f"{key} is {value}."
                self._record_rule_turn(command, reply)
                return EngineResponse(text=reply, intent=intent)
            return EngineResponse(text="I don't remember that yet.", intent=intent)

        if intent == "forget":
            key = self.clean_command(command).replace("forget ", "", 1).strip()
            if forget(key, memory_path=self.memory_path):
                reply = "I have forgotten that."
                self._record_rule_turn(command, reply)
                return EngineResponse(text=reply, intent=intent)
            return EngineResponse(text="I don't have that memory.", intent=intent)

        # Conversational intents & open-ended natural language: use LLM if available, else rule fallback.
        if intent in ("greeting", "status", "thanks", "unknown"):
            llm_label = "llm" if intent == "unknown" else intent
            llm_response = self._respond_with_llm(command, intent_label=llm_label)
            if llm_response is not None:
                return llm_response

        if intent == "greeting":
            return EngineResponse(text="Hello! How are you?", intent=intent)
        if intent == "status":
            return EngineResponse(
                text="I am functioning perfectly. Thank you for asking.",
                intent=intent,
            )
        if intent == "thanks":
            return EngineResponse(text="You're welcome.", intent=intent)

        return EngineResponse(
            text="I am sorry, I don't understand that yet.",
            intent=intent,
        )
