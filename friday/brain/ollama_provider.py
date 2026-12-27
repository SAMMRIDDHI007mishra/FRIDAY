"""Local Ollama provider implementing FRIDAY's LLMProvider interface."""

from __future__ import annotations

import base64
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
        payload = self._build_payload(messages, tools, temperature, stream=False)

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
        return BrainResponse(
            text=str(message_obj.get("content", "")).strip(),
            tool_calls=self._parse_tool_calls(message_obj.get("tool_calls") or []),
            provider=self.name,
            model=self.model,
        )

    def _build_payload(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        stream: bool,
    ) -> dict[str, Any]:
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "tool" and msg.tool_name:
                entry["name"] = msg.tool_name
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}} for tc in msg.tool_calls
                ]
            formatted.append(entry)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "stream": stream,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": schema} for schema in tools]
        return payload

    @staticmethod
    def _parse_tool_calls(raw_calls: list[dict[str, Any]], offset: int = 0) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls, start=offset):
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name", ""))
            fn_args = fn.get("arguments") or {}
            if isinstance(fn_args, dict) and fn_name:
                calls.append(ToolCall(id=f"ollama_{idx}_{fn_name}", name=fn_name, arguments=fn_args))
        return calls

    def describe_image(self, image_jpeg: bytes, prompt: str) -> str:
        message = {"role": "user", "content": prompt, "images": [base64.b64encode(image_jpeg).decode("ascii")]}
        try:
            with httpx.Client(timeout=55.0, transport=self._transport) as client:
                response = client.post(
                    f"{self.base_url}/api/chat", json={"model": self.model, "messages": [message], "stream": False}
                )
            response.raise_for_status()
            return str(response.json()["message"]["content"]).strip()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise LLMProviderError(f"Ollama image request failed (is '{self.model}' a vision model?): {exc}") from exc

    def generate_stream(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
    ) -> Iterator[str]:
        for event in self.stream_events(messages, tools=None, temperature=temperature):
            if isinstance(event, str):
                yield event

    def stream_events(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> Iterator[str | BrainResponse]:
        payload = self._build_payload(messages, tools, temperature, stream=True)
        chunks: list[str] = []
        calls: list[ToolCall] = []
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                    if response.status_code >= 400:
                        raise LLMProviderError(f"Ollama stream error ({response.status_code})")
                    for line in response.iter_lines():
                        if not line:
                            continue
                        try:
                            message = json.loads(line).get("message") or {}
                        except ValueError:
                            continue
                        calls.extend(self._parse_tool_calls(message.get("tool_calls") or [], offset=len(calls)))
                        if message.get("content"):
                            chunks.append(str(message["content"]))
                            yield chunks[-1]
        except httpx.HTTPError as exc:
            self.last_error = f"Ollama stream failed: {exc}"
            raise LLMProviderError(self.last_error) from exc
        self.last_error = None
        yield BrainResponse(text="".join(chunks).strip(), tool_calls=calls, provider=self.name, model=self.model)
