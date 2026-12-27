"""OpenAI-compatible API provider (OpenAI, Azure-compatible, Groq, OpenRouter, LM Studio) via httpx."""

from __future__ import annotations

import base64
import json
import logging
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

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _sanitize_error(message: str, secret: str) -> str:
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


class OpenAIProvider(LLMProvider):
    """Calls OpenAI (or any OpenAI-compatible Chat Completions endpoint) with tool calling and SSE streaming."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)).rstrip("/")
        self.model = (model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)).strip() or DEFAULT_OPENAI_MODEL
        self.timeout_seconds = timeout_seconds
        self._transport = transport

        self.last_error: str | None = None
        self.model_notice: str | None = None
        self.connected: bool = False

    @property
    def name(self) -> str:
        return "openai"

    def is_available(self) -> bool:
        return bool(self._api_key)

    def status_info(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.is_available(),
            "connected": self.connected if self.last_error is None else False,
            "model": self.model,
            "last_error": self.last_error,
            "notice": self.model_notice,
        }

    def verify_connection(self) -> tuple[bool, str | None]:
        if not self.is_available():
            self.connected = False
            self.last_error = "OPENAI_API_KEY is not configured in environment or .env."
            return False, self.last_error
        try:
            self.generate([ChatMessage(role="user", content="Reply with OK.")], tools=None, temperature=0.0)
            return True, None
        except Exception as exc:  # noqa: BLE001
            err = _sanitize_error(str(exc), self._api_key)
            self.connected = False
            self.last_error = err
            return False, err

    def _build_payload(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        stream: bool = False,
    ) -> dict[str, Any]:
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or f"call_{msg.tool_name or 'tool'}",
                        "name": msg.tool_name or "tool",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
                formatted.append(entry)
            else:
                formatted.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for t in tools
            ]
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        if not self.is_available():
            self.connected = False
            self.last_error = "OPENAI_API_KEY is not configured."
            raise LLMProviderError(self.last_error)

        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, tools, temperature, stream=False)

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                response = client.post(url, headers=self._headers(), json=payload)
        except httpx.HTTPError as exc:
            err = _sanitize_error(f"OpenAI request failed: {exc}", self._api_key)
            self.connected = False
            self.last_error = err
            raise LLMProviderError(err) from exc

        if response.status_code >= 400:
            try:
                err_msg = response.json().get("error", {}).get("message", response.text[:240])
            except ValueError:
                err_msg = response.text[:240]
            err_msg = _sanitize_error(str(err_msg), self._api_key)
            self.connected = False
            self.last_error = f"OpenAI API error ({response.status_code}): {err_msg}"
            err = LLMProviderError(self.last_error)
            setattr(err, "status_code", response.status_code)
            raise err

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMProviderError("OpenAI API returned invalid JSON.") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError("OpenAI API returned no choices.")

        message_obj = choices[0].get("message") or {}
        text = str(message_obj.get("content") or "").strip()
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(message_obj.get("tool_calls") or []):
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except ValueError:
                parsed_args = {}
            if fn_name and isinstance(parsed_args, dict):
                tool_calls.append(
                    ToolCall(
                        id=str(tc.get("id") or f"openai_{idx}_{fn_name}"),
                        name=fn_name,
                        arguments=parsed_args,
                    )
                )

        self.connected = True
        self.last_error = None
        return BrainResponse(
            text=text,
            tool_calls=tool_calls,
            provider=self.name,
            model=str(data.get("model") or self.model),
        )

    def describe_image(self, image_jpeg: bytes, prompt: str) -> str:
        if not self.is_available():
            raise LLMProviderError("OPENAI_API_KEY is not configured.")
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode("ascii")
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": data_url}}]
        try:
            with httpx.Client(timeout=45.0, transport=self._transport) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json={"model": self.model, "messages": [{"role": "user", "content": content}]},
                )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"] or "").strip()
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(_sanitize_error(f"OpenAI image request failed: {exc}", self._api_key)) from exc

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
        if not self.is_available():
            raise LLMProviderError("OPENAI_API_KEY is not configured.")

        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(messages, tools=tools, temperature=temperature, stream=True)
        chunks: list[str] = []
        # Tool calls arrive as fragments keyed by index; arguments are concatenated JSON text.
        partial_calls: dict[int, dict[str, str]] = {}
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                with client.stream("POST", url, headers=self._headers(), json=payload) as response:
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", "ignore")[:240]
                        err = _sanitize_error(f"OpenAI stream error ({response.status_code}): {body}", self._api_key)
                        self.connected = False
                        self.last_error = err
                        raise LLMProviderError(err)
                    for line in response.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        chunk_str = line[5:].strip()
                        if chunk_str == "[DONE]":
                            break
                        try:
                            data = json.loads(chunk_str)
                        except ValueError:
                            continue
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            chunks.append(str(delta["content"]))
                            yield chunks[-1]
                        for pos, frag in enumerate(delta.get("tool_calls") or []):
                            idx = frag.get("index")
                            call = partial_calls.setdefault(pos if idx is None else int(idx), {"id": "", "name": "", "args": ""})
                            fn = frag.get("function") or {}
                            call["id"] = str(frag.get("id") or call["id"])
                            call["name"] = str(fn.get("name") or call["name"])
                            call["args"] += str(fn.get("arguments") or "")
        except httpx.HTTPError as exc:
            err = _sanitize_error(f"OpenAI stream failed: {exc}", self._api_key)
            self.connected = False
            self.last_error = err
            raise LLMProviderError(err) from exc

        self.connected = True
        self.last_error = None
        calls: list[ToolCall] = []
        for idx, call in sorted(partial_calls.items()):
            try:
                args = json.loads(call["args"] or "{}")
            except ValueError:
                args = {}
            if call["name"]:
                calls.append(
                    ToolCall(
                        id=call["id"] or f"openai_{idx}_{call['name']}",
                        name=call["name"],
                        arguments=args if isinstance(args, dict) else {},
                    )
                )
        yield BrainResponse(text="".join(chunks).strip(), tool_calls=calls, provider=self.name, model=self.model)
