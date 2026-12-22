"""Local Ollama provider implementing FRIDAY's LLMProvider interface."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx

from friday.brain.base import (
    BrainResponse,
    ChatMessage,
    LLMProvider,
    LLMProviderError,
    ToolCall,
)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


class OllamaProvider(LLMProvider):
    """Calls a locally running Ollama server via HTTP."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
        self.model = (model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)).strip()
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self.last_error: str | None = None
        self.connected: bool = False

    @property
    def name(self) -> str:
        return "ollama"

    def status_info(self) -> dict[str, Any]:
        avail = self.is_available()
        return {
            "provider": self.name,
            "configured": avail,
            "connected": avail and self.last_error is None,
            "model": self.model,
            "last_error": self.last_error,
            "notice": None,
        }

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=1.5, transport=self._transport) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        formatted_messages: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "tool" and msg.tool_name:
                entry["name"] = msg.tool_name
            formatted_messages.append(entry)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": tool_schema} for tool_schema in tools
            ]

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc

        if response.status_code >= 400:
            raise LLMProviderError(f"Ollama API error ({response.status_code}): {response.text[:200]}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMProviderError("Ollama returned invalid JSON.") from exc

        message_obj = data.get("message") or {}
        content = str(message_obj.get("content", "")).strip()
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(message_obj.get("tool_calls") or []):
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name", ""))
            fn_args = fn.get("arguments") or {}
            if isinstance(fn_args, dict) and fn_name:
                tool_calls.append(ToolCall(id=f"ollama_{idx}_{fn_name}", name=fn_name, arguments=fn_args))

        return BrainResponse(
            text=content,
            tool_calls=tool_calls,
            provider=self.name,
            model=self.model,
        )

    def generate_stream(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
    ) -> Iterator[str]:
        formatted_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
            if msg.role in ("system", "user", "assistant")
        ]
        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status_code >= 400:
                        raise LLMProviderError(f"Ollama stream error ({response.status_code})")
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except ValueError:
                            continue
                        chunk = (data.get("message") or {}).get("content")
                        if chunk:
                            yield str(chunk)
        except httpx.HTTPError as exc:
            self.last_error = f"Ollama stream failed: {exc}"
            raise LLMProviderError(self.last_error) from exc
