"""AI Brain package containing provider-independent LLM abstractions."""

from friday.brain.base import BrainResponse, ChatMessage, LLMProvider, LLMProviderError, ToolCall
from friday.brain.context import ConversationContext
from friday.brain.factory import create_provider
from friday.brain.gemini_provider import GeminiProvider
from friday.brain.ollama_provider import OllamaProvider
from friday.brain.prompts import build_system_prompt

__all__ = [
    "BrainResponse",
    "ChatMessage",
    "ConversationContext",
    "GeminiProvider",
    "LLMProvider",
    "LLMProviderError",
    "OllamaProvider",
    "ToolCall",
    "build_system_prompt",
    "create_provider",
]
