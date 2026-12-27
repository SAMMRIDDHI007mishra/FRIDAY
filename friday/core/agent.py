"""Bounded autonomous agent loop implementing OBSERVE -> UNDERSTAND -> PLAN -> EXECUTE -> VERIFY -> RESPOND."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from friday.brain.base import BrainResponse, ChatMessage, LLMProvider, LLMProviderError, ToolCall
from friday.tools.base import PermissionLevel, ToolResult
from friday.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentRunResult:
    """Outcome of running the bounded agent loop for a single user request."""

    text: str
    provider: str
    steps_taken: int
    model: str = ""
    tools_used: list[str] = field(default_factory=list)
    terminated_early: bool = False


class AgentLoop:
    """Executes bounded multi-step tool-calling loops with verification and loop protection."""

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        max_steps: int = 5,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.provider = provider
        self.registry = registry
        self.max_steps = max_steps

    def run(
        self,
        system_prompt: str,
        history: list[ChatMessage],
        user_input: str,
    ) -> AgentRunResult:
        """Run one bounded agent turn and return a verified final answer."""
        for event in self._run(system_prompt, history, user_input, stream=False):
            if isinstance(event, AgentRunResult):
                return event
        raise LLMProviderError("Agent loop ended without a result.")

    def run_stream(
        self,
        system_prompt: str,
        history: list[ChatMessage],
        user_input: str,
    ) -> Iterator[dict[str, Any] | AgentRunResult]:
        """Yield token and tool-step events live, then the final AgentRunResult."""
        yield from self._run(system_prompt, history, user_input, stream=True)

    def _think(
        self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None, stream: bool
    ) -> Iterator[dict[str, Any] | BrainResponse]:
        if not stream:
            yield self.provider.generate(messages, tools=tools)
            return
        for event in self.provider.stream_events(messages, tools=tools):
            yield {"type": "token", "token": event} if isinstance(event, str) else event

    def _execute_calls(self, calls: list[ToolCall]) -> list[ToolResult]:
        """Run a step's tools; independent read-only lookups run side by side."""
        definitions = [self.registry.get(tc.name) for tc in calls]
        parallel = len(calls) > 1 and all(
            d is not None and d.permission == PermissionLevel.READ_ONLY for d in definitions
        )
        if not parallel:
            return [self.registry.execute(tc.name, tc.arguments) for tc in calls]
        with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
            return list(pool.map(lambda tc: self.registry.execute(tc.name, tc.arguments), calls))

    def _run(
        self, system_prompt: str, history: list[ChatMessage], user_input: str, stream: bool
    ) -> Iterator[dict[str, Any] | AgentRunResult]:
        working_messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            *history,
            ChatMessage(role="user", content=user_input),
        ]
        tool_declarations = self.registry.export_declarations()
        seen_calls: set[tuple[str, str]] = set()
        tools_used: list[str] = []
        last_model = ""

        for step in range(1, self.max_steps + 1):
            brain_response: BrainResponse | None = None
            for event in self._think(working_messages, tool_declarations, stream):
                if isinstance(event, BrainResponse):
                    brain_response = event
                else:
                    yield event
            if brain_response is None:
                raise LLMProviderError("The model ended its response unexpectedly.")
            last_model = brain_response.model or last_model
            provider_name = brain_response.provider or self.provider.name

            # No tool calls requested: model produced its final response.
            if not brain_response.tool_calls:
                yield AgentRunResult(
                    text=brain_response.text or "I am ready to help, though I had no response text.",
                    provider=provider_name,
                    model=last_model,
                    steps_taken=step,
                    tools_used=tools_used,
                )
                return

            calls = list(brain_response.tool_calls)
            working_messages.append(
                ChatMessage(role="assistant", content=brain_response.text, tool_calls=tuple(calls))
            )
            for tc in calls:
                signature = (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                if signature in seen_calls:
                    logger.warning("Detected repeated identical tool call '%s'; halting loop.", tc.name)
                    yield AgentRunResult(
                        text=(
                            brain_response.text
                            or f"Stopped repeating '{tc.name}' to prevent an infinite tool loop."
                        ),
                        provider=provider_name,
                        model=last_model,
                        steps_taken=step,
                        tools_used=tools_used,
                        terminated_early=True,
                    )
                    return
                seen_calls.add(signature)

            for tc in calls:
                yield {"type": "tool", "id": tc.id, "name": tc.name, "status": "running"}
            for tc, result in zip(calls, self._execute_calls(calls)):
                tools_used.append(tc.name)
                yield {
                    "type": "tool",
                    "id": tc.id,
                    "name": tc.name,
                    "status": "done" if result.success else "failed",
                    "duration_ms": round(result.duration_ms),
                    "preview": (result.output or result.error or "")[:160],
                }
                # Feed verified or error outcome explicitly back to the model.
                tool_payload = {
                    "success": result.success,
                    "verified": result.verified,
                    "output": result.output,
                    "error": result.error,
                }
                working_messages.append(
                    ChatMessage(
                        role="tool",
                        tool_name=tc.name,
                        tool_call_id=tc.id,
                        content=json.dumps(tool_payload, ensure_ascii=False),
                    )
                )

        # Max steps reached: ask model once without tools to summarize observed results.
        wrap_up = [
            *working_messages,
            ChatMessage(
                role="user",
                content="Maximum tool steps reached. Summarize only what you directly observed and verified.",
            ),
        ]
        summary_text = ""
        try:
            for event in self._think(wrap_up, None, stream):
                if isinstance(event, BrainResponse):
                    summary_text = event.text
                else:
                    yield event
        except LLMProviderError:
            pass

        yield AgentRunResult(
            text=summary_text or "Reached the maximum tool execution steps for this turn.",
            provider=self.provider.name,
            model=last_model,
            steps_taken=self.max_steps,
            tools_used=tools_used,
            terminated_early=True,
        )
