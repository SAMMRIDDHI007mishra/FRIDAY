"""Failover wrapper chaining multiple LLMProviders with transient retry/backoff."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from friday.brain.base import BrainResponse, ChatMessage, LLMProvider, LLMProviderError

logger = logging.getLogger(__name__)


class FailoverProvider(LLMProvider):
    """Tries configured LLMProviders in priority order, switching cleanly on outage or error."""

    def __init__(self, providers: list[LLMProvider]) -> None:
        self.providers = [p for p in providers if p is not None]
        self._active_index = 0
        self.last_error: str | None = None
        self.model_notice: str | None = None

    @property
    def active_provider(self) -> LLMProvider | None:
        if not self.providers:
            return None
        idx = min(self._active_index, len(self.providers) - 1)
        return self.providers[idx]

    @property
    def name(self) -> str:
        active = self.active_provider
        return active.name if active is not None else "rules"

    @property
    def model(self) -> str:
        active = self.active_provider
        return str(getattr(active, "model", "")) if active is not None else ""

    def is_available(self) -> bool:
        return any(p.is_available() for p in self.providers)

    def status_info(self) -> dict[str, Any]:
        active = self.active_provider
        if active is None:
            return {
                "provider": "rules",
                "configured": False,
                "connected": False,
                "model": "",
                "last_error": self.last_error or "No LLM provider configured.",
                "notice": self.model_notice,
                "chain": [],
            }
        info = dict(active.status_info())
        info["notice"] = self.model_notice or info.get("notice")
        info["chain"] = [
            {
                "provider": p.name,
                "model": str(getattr(p, "model", "")),
                "available": p.is_available(),
            }
            for p in self.providers
        ]
        return info

    def verify_connection(self) -> tuple[bool, str | None]:
        errors: list[str] = []
        for idx, provider in enumerate(self.providers):
            if not provider.is_available():
                continue
            if hasattr(provider, "verify_connection"):
                ok, err = provider.verify_connection()
                if ok:
                    self._active_index = idx
                    self.last_error = None
                    if idx > 0:
                        self.model_notice = (
                            f"Primary provider unavailable; failed over to '{provider.name}' ({getattr(provider, 'model', '')})."
                        )
                    return True, None
                errors.append(f"{provider.name}: {err}")
            else:
                self._active_index = idx
                self.last_error = None
                return True, None

        self.last_error = "; ".join(errors) if errors else "No LLM provider available."
        return False, self.last_error

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        if not self.providers:
            raise LLMProviderError("No LLM providers configured.")

        errors: list[str] = []
        order = list(range(self._active_index, len(self.providers))) + list(range(0, self._active_index))
        for idx in order:
            provider = self.providers[idx]
            if not provider.is_available():
                continue
            try:
                res = provider.generate(messages, tools=tools, temperature=temperature)
                if idx != self._active_index:
                    prev_name = self.providers[self._active_index].name
                    self.model_notice = f"Switched from '{prev_name}' to '{provider.name}' ({res.model})."
                    self._active_index = idx
                self.last_error = None
                return res
            except LLMProviderError as exc:
                logger.warning("Provider '%s' failed (%s); trying next in chain.", provider.name, exc)
                errors.append(f"{provider.name}: {exc}")

        self.last_error = "; ".join(errors) if errors else "All LLM providers unavailable."
        raise LLMProviderError(self.last_error)

    def generate_stream(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.7,
    ) -> Iterator[str]:
        if not self.providers:
            raise LLMProviderError("No LLM providers configured.")

        errors: list[str] = []
        order = list(range(self._active_index, len(self.providers))) + list(range(0, self._active_index))
        for idx in order:
            provider = self.providers[idx]
            if not provider.is_available():
                continue
            emitted = False
            try:
                for chunk in provider.generate_stream(messages, temperature=temperature):
                    emitted = True
                    yield chunk
                self._active_index = idx
                self.last_error = None
                return
            except LLMProviderError as exc:
                if emitted:
                    raise
                logger.warning("Streaming provider '%s' failed (%s); trying fallback.", provider.name, exc)
                errors.append(f"{provider.name}: {exc}")

        self.last_error = "; ".join(errors) if errors else "All LLM providers unavailable."
        raise LLMProviderError(self.last_error)
