"""Google Gemini API provider implementing FRIDAY's LLMProvider interface."""

from __future__ import annotations

import logging
import os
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

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(LLMProvider):
    """Calls the Gemini generateContent REST API using httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = model.strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def name(self) -> str:
        return "gemini"

    def is_available(self) -> bool:
        return bool(self._api_key)

    def _build_payload(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                part = {
                    "functionResponse": {
                        "name": msg.tool_name or "tool",
                        "response": {"result": msg.content},
                    }
                }
                if contents and contents[-1]["role"] == "user" and all(
                    "functionResponse" in p for p in contents[-1]["parts"]
                ):
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]

        return payload

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        if not self.is_available():
            raise LLMProviderError("GEMINI_API_KEY is not configured.")

        url = f"{GEMINI_API_BASE}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = self._build_payload(messages, tools, temperature)

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc

        if response.status_code >= 400:
            # Never log headers or API keys; report status and brief body error only.
            try:
                err_msg = response.json().get("error", {}).get("message", response.text[:200])
            except ValueError:
                err_msg = response.text[:200]
            raise LLMProviderError(f"Gemini API error ({response.status_code}): {err_msg}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMProviderError("Gemini API returned invalid JSON.") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("Gemini API returned no response candidates.")

        parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, part in enumerate(parts):
            if "text" in part and part["text"]:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fn_call = part["functionCall"]
                fn_name = str(fn_call.get("name", ""))
                fn_args = fn_call.get("args") or {}
                if not isinstance(fn_args, dict):
                    fn_args = {}
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_{idx}_{fn_name}",
                        name=fn_name,
                        arguments=fn_args,
                    )
                )

        return BrainResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            provider=self.name,
            model=self.model,
        )
