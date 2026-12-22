"""AI brain abstraction, providers, failover, context window, and system prompt builders."""

from friday.brain.base import (
    BrainResponse,
    ChatMessage,
    LLMProvider,
    LLMProviderError,
    ToolCall,
)
from friday.brain.context import ConversationContext
from friday.brain.factory import available_provider_names, create_provider
from friday.brain.failover import FailoverProvider
from friday.brain.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiProvider
from friday.brain.ollama_provider import DEFAULT_OLLAMA_MODEL, OllamaProvider
from friday.brain.openai_provider import DEFAULT_OPENAI_MODEL, OpenAIProvider
from friday.brain.prompts import build_system_prompt

__all__ = [
    "BrainResponse",
    "ChatMessage",
    "ConversationContext",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "FailoverProvider",
    "GeminiProvider",
    "LLMProvider",
    "LLMProviderError",
    "OllamaProvider",
    "OpenAIProvider",
    "ToolCall",
    "available_provider_names",
    "build_system_prompt",
    "create_provider",
]
