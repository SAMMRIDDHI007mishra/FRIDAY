"""Google Gemini API provider using the official google-genai SDK (and httpx transport for tests)."""

from __future__ import annotations

import base64
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from friday.brain.base import (
    BrainResponse,
    ChatMessage,
    LLMProvider,
    LLMProviderError,
    ToolCall,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sanitize_error(message: str, secret: str) -> str:
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _is_model_unavailable_error(status_code: int | None, message: str) -> bool:
    msg = message.lower()
    return status_code == 404 or "no longer available" in msg or "not found" in msg


def _is_transient_error(status_code: int | None, message: str) -> bool:
    if status_code in (429, 500, 502, 503, 504):
        return True
    msg = message.lower()
    return any(tok in msg for tok in ("timeout", "timed out", "temporarily unavailable", "rate limit", "overloaded"))


class GeminiProvider(LLMProvider):
    """Calls Google Gemini using the official google-genai SDK (with httpx fallback for MockTransport tests)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if api_key is None and not os.getenv("GEMINI_API_KEY"):
            env_file = _PROJECT_ROOT / ".env"
            if env_file.exists():
                load_dotenv(dotenv_path=env_file, override=False)

        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = model.strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._sdk_client = None

        self.last_error: str | None = None
        self.model_notice: str | None = None
        self.connected: bool = False

    @property
    def name(self) -> str:
        return "gemini"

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

    def _get_sdk_client(self):
        if self._sdk_client is None:
            from google import genai
            from google.genai import types

            timeout_ms = max(1000, int(self.timeout_seconds * 1000))
            self._sdk_client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._sdk_client

    def verify_connection(self) -> tuple[bool, str | None]:
        """Verify Gemini generateContent works at startup (triggering model failover if needed)."""
        if not self.is_available():
            self.connected = False
            self.last_error = "GEMINI_API_KEY is not configured in environment or .env."
            return False, self.last_error

        try:
            self.generate(
                [ChatMessage(role="user", content="Reply with OK.")],
                tools=None,
                temperature=0.0,
            )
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
                    fc_part: dict[str, Any] = {
                        "functionCall": {"name": tc.name, "args": tc.arguments}
                    }
                    if tc.thought_signature:
                        fc_part["thoughtSignature"] = tc.thought_signature
                    parts.append(fc_part)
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

    def _generate_via_httpx(
        self,
        model_name: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> BrainResponse:
        url = f"{GEMINI_API_BASE}/models/{model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload = self._build_payload(messages, tools, temperature)

        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMProviderError(_sanitize_error(f"Gemini request failed: {exc}", self._api_key)) from exc

        if response.status_code >= 400:
            try:
                err_msg = response.json().get("error", {}).get("message", response.text[:240])
            except ValueError:
                err_msg = response.text[:240]
            err_msg = _sanitize_error(str(err_msg), self._api_key)
            err = LLMProviderError(f"Gemini API error ({response.status_code}): {err_msg}")
            setattr(err, "status_code", response.status_code)
            raise err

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
            if part.get("thought"):
                continue
            if "text" in part and part["text"]:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fn_call = part["functionCall"]
                fn_name = str(fn_call.get("name", ""))
                fn_args = fn_call.get("args") or {}
                if not isinstance(fn_args, dict):
                    fn_args = {}
                thought_sig = part.get("thoughtSignature")
                tool_calls.append(
                    ToolCall(
                        id=str(fn_call.get("id") or f"gemini_{idx}_{fn_name}"),
                        name=fn_name,
                        arguments=fn_args,
                        thought_signature=str(thought_sig) if thought_sig else None,
                    )
                )

        return BrainResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            provider=self.name,
            model=model_name,
        )

    @staticmethod
    def _build_sdk_request(
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> tuple[list[Any], Any]:
        from google.genai import types

        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
            elif msg.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg.content)]))
            elif msg.role == "assistant":
                parts: list[types.Part] = []
                if msg.content:
                    parts.append(types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    sig_bytes: bytes | None = None
                    if tc.thought_signature:
                        try:
                            sig_bytes = base64.b64decode(tc.thought_signature)
                        except Exception:  # noqa: BLE001
                            sig_bytes = None
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(name=tc.name, args=tc.arguments),
                            thought_signature=sig_bytes,
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif msg.role == "tool":
                fr_part = types.Part.from_function_response(
                    name=msg.tool_name or "tool",
                    response={"result": msg.content},
                )
                if contents and contents[-1].role == "user" and contents[-1].parts and all(
                    p.function_response is not None for p in contents[-1].parts
                ):
                    contents[-1].parts.append(fr_part)
                else:
                    contents.append(types.Content(role="user", parts=[fr_part]))

        tool_objs: list[types.Tool] | None = None
        if tools:
            decls = [
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t.get("description", ""),
                    parameters_json_schema=t.get("parameters"),
                )
                for t in tools
            ]
            tool_objs = [types.Tool(function_declarations=decls)]

        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            temperature=temperature,
            tools=tool_objs,
        )
        return contents, config

    @staticmethod
    def _parse_sdk_parts(parts: list[Any], offset: int = 0) -> tuple[list[str], list[ToolCall]]:
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(parts, start=offset):
            if getattr(part, "thought", False):
                continue
            if getattr(part, "text", None):
                text_chunks.append(str(part.text))
            fc = getattr(part, "function_call", None)
            if fc is not None:
                sig = getattr(part, "thought_signature", None)
                if isinstance(sig, (bytes, bytearray)):
                    sig = base64.b64encode(sig).decode("ascii")
                tool_calls.append(
                    ToolCall(
                        id=str(getattr(fc, "id", None) or f"gemini_{idx}_{fc.name}"),
                        name=str(fc.name),
                        arguments=dict(fc.args or {}),
                        thought_signature=str(sig) if sig else None,
                    )
                )
        return text_chunks, tool_calls

    def _generate_via_sdk(
        self,
        model_name: str,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
        temperature: float,
    ) -> BrainResponse:
        from google.genai import errors as genai_errors

        client = self._get_sdk_client()
        contents, config = self._build_sdk_request(messages, tools, temperature)

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            err_msg = _sanitize_error(str(exc.message or exc), self._api_key)
            status = getattr(exc, "code", None)
            err = LLMProviderError(f"Gemini API error ({status}): {err_msg}")
            setattr(err, "status_code", status)
            raise err from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMProviderError(_sanitize_error(f"Gemini SDK request failed: {exc}", self._api_key)) from exc

        candidates = getattr(response, "candidates", None) or []
        if not candidates or not getattr(candidates[0], "content", None):
            raise LLMProviderError("Gemini API returned no response candidates.")

        text_chunks, tool_calls = self._parse_sdk_parts(candidates[0].content.parts or [])
        return BrainResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            provider=self.name,
            model=model_name,
        )

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        if not self.is_available():
            self.connected = False
            self.last_error = "GEMINI_API_KEY is not configured."
            raise LLMProviderError(self.last_error)

        models_to_try = [self.model]
        if self._transport is None:
            for fallback in FALLBACK_GEMINI_MODELS:
                if fallback not in models_to_try:
                    models_to_try.append(fallback)

        last_exc: LLMProviderError | None = None
        for idx, candidate_model in enumerate(models_to_try):
            try:
                if self._transport is not None:
                    res = self._generate_via_httpx(candidate_model, messages, tools, temperature)
                else:
                    res = self._generate_via_sdk(candidate_model, messages, tools, temperature)

                if idx > 0 and candidate_model != self.model:
                    prev_model = self.model
                    self.model = candidate_model
                    self.model_notice = (
                        f"Configured model '{prev_model}' was unavailable; switched to '{candidate_model}'."
                    )
                    logger.warning(self.model_notice)

                self.connected = True
                self.last_error = None
                return res
            except LLMProviderError as exc:
                last_exc = exc
                status_code = getattr(exc, "status_code", None)
                if _is_transient_error(status_code, str(exc)) and self._transport is None:
                    logger.warning("Transient Gemini error on '%s' (%s); retrying once.", candidate_model, exc)
                    time.sleep(0.6)
                    try:
                        res = self._generate_via_sdk(candidate_model, messages, tools, temperature)
                        self.connected = True
                        self.last_error = None
                        return res
                    except LLMProviderError as retry_exc:
                        last_exc = retry_exc
                        status_code = getattr(retry_exc, "status_code", None)
                if _is_model_unavailable_error(status_code, str(last_exc)) and idx + 1 < len(models_to_try):
                    logger.warning("Gemini model '%s' unavailable (%s); trying fallback.", candidate_model, last_exc)
                    continue
                self.connected = False
                self.last_error = str(last_exc)
                raise last_exc from exc

        self.connected = False
        self.last_error = str(last_exc) if last_exc else "Gemini request failed."
        assert last_exc is not None
        raise last_exc

    def describe_image(self, image_jpeg: bytes, prompt: str) -> str:
        if not self.is_available():
            raise LLMProviderError("GEMINI_API_KEY is not configured.")
        parts = [
            {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(image_jpeg).decode("ascii")}},
            {"text": prompt},
        ]
        try:
            with httpx.Client(timeout=45.0, transport=self._transport) as client:
                response = client.post(
                    f"{GEMINI_API_BASE}/models/{self.model}:generateContent",
                    headers={"x-goog-api-key": self._api_key},
                    json={"contents": [{"role": "user", "parts": parts}]},
                )
            response.raise_for_status()
            found = response.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in found if not p.get("thought")).strip()
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(_sanitize_error(f"Gemini image request failed: {exc}", self._api_key)) from exc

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
        """Stream text and collect tool calls using the official google-genai streaming API."""
        if not self.is_available():
            raise LLMProviderError("GEMINI_API_KEY is not configured.")
        if self._transport is not None:
            res = self.generate(messages, tools=tools, temperature=temperature)
            if res.text:
                yield res.text
            yield res
            return

        from google.genai import errors as genai_errors

        client = self._get_sdk_client()
        contents, config = self._build_sdk_request(messages, tools, temperature)
        models_to_try = [self.model] + [m for m in FALLBACK_GEMINI_MODELS if m != self.model]
        attempts = [(models_to_try[0], True)] + [(m, False) for m in models_to_try[1:]]
        position = 0
        while position < len(attempts):
            candidate, may_retry = attempts[position]
            chunks: list[str] = []
            calls: list[ToolCall] = []
            seen_parts = 0
            try:
                for chunk in client.models.generate_content_stream(model=candidate, contents=contents, config=config):
                    candidates = getattr(chunk, "candidates", None) or []
                    content = getattr(candidates[0], "content", None) if candidates else None
                    parts = getattr(content, "parts", None) or []
                    texts, new_calls = self._parse_sdk_parts(parts, offset=seen_parts)
                    seen_parts += len(parts)
                    calls.extend(new_calls)
                    for text in texts:
                        chunks.append(text)
                        yield text
            except Exception as exc:  # noqa: BLE001 - normalized to LLMProviderError
                is_api = isinstance(exc, genai_errors.APIError)
                status = getattr(exc, "code", None) if is_api else None
                detail = _sanitize_error(str(getattr(exc, "message", None) or exc), self._api_key)
                if not chunks:
                    if may_retry and _is_transient_error(status, detail):
                        attempts[position] = (candidate, False)
                        time.sleep(0.6)
                        continue
                    if _is_model_unavailable_error(status, detail) and position + 1 < len(attempts):
                        position += 1
                        continue
                self.connected = False
                self.last_error = f"Gemini stream error ({status}): {detail}" if is_api else f"Gemini stream failed: {detail}"
                raise LLMProviderError(self.last_error) from exc

            if not chunks and not calls:
                self.last_error = "Gemini returned an empty response (it may have been blocked)."
                raise LLMProviderError(self.last_error)
            if candidate != self.model:
                self.model_notice = f"Configured model '{self.model}' was unavailable; switched to '{candidate}'."
                self.model = candidate
            self.connected = True
            self.last_error = None
            yield BrainResponse(text="".join(chunks).strip(), tool_calls=calls, provider=self.name, model=candidate)
            return
