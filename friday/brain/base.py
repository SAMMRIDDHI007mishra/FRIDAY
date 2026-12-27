"""Provider-independent interfaces and data structures for FRIDAY's AI brain."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """Represents a structured tool invocation requested by a model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought_signature: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    """A single turn or tool message in FRIDAY's conversation context."""

    role: Role
    content: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class BrainResponse:
    """Normalized output returned by any LLMProvider implementation."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    raw_error: str | None = None


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider encounters a transport or API error."""


class LLMProvider(ABC):
    """Abstract interface that all AI model providers must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g., 'gemini', 'ollama')."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider is configured and ready to accept requests."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        """Generate a response (and optional tool calls) from conversation messages."""

    def generate_stream(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """Yield incremental response text chunks (defaults to single non-streaming call)."""
        res = self.generate(messages, tools=None, temperature=temperature)
        if res.text:
            yield res.text

    def stream_events(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> Iterator[str | BrainResponse]:
        """Yield text deltas as they arrive, then exactly one final BrainResponse (with any tool calls).

        Providers without native tool streaming inherit this fallback, which emits the text in one piece.
        """
        if tools:
            res = self.generate(messages, tools=tools, temperature=temperature)
            if res.text:
                yield res.text
            yield res
            return
        chunks: list[str] = []
        for chunk in self.generate_stream(messages, temperature=temperature):
            chunks.append(chunk)
            yield chunk
        yield BrainResponse(
            text="".join(chunks).strip(), provider=self.name, model=str(getattr(self, "model", ""))
        )

    def describe_image(self, image_jpeg: bytes, prompt: str) -> str:
        """Answer a question about one JPEG image."""
        raise LLMProviderError(f"The '{self.name}' provider cannot look at images.")

    def status_info(self) -> dict[str, Any]:
        """Return safe diagnostic status for this provider (never includes secrets)."""
        return {
            "provider": self.name,
            "configured": self.is_available(),
            "connected": self.is_available(),
            "model": str(getattr(self, "model", "")),
            "last_error": getattr(self, "last_error", None),
            "notice": getattr(self, "model_notice", None),
        }
