"""Bounded autonomous agent loop implementing OBSERVE -> UNDERSTAND -> PLAN -> EXECUTE -> VERIFY -> RESPOND."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from friday.brain.base import ChatMessage, LLMProvider, LLMProviderError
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
            brain_response = self.provider.generate(working_messages, tools=tool_declarations)
            last_model = brain_response.model or last_model

            # No tool calls requested: model produced its final response.
            if not brain_response.tool_calls:
                final_text = brain_response.text or "I am ready to help, though I had no response text."
                return AgentRunResult(
                    text=final_text,
                    provider=brain_response.provider or self.provider.name,
                    model=last_model,
                    steps_taken=step,
                    tools_used=tools_used,
                )

            working_messages.append(
                ChatMessage(
                    role="assistant",
                    content=brain_response.text,
                    tool_calls=tuple(brain_response.tool_calls),
                )
            )

            for tc in brain_response.tool_calls:
                call_signature = (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                if call_signature in seen_calls:
                    logger.warning("Detected repeated identical tool call '%s'; halting loop.", tc.name)
                    return AgentRunResult(
                        text=(
                            brain_response.text
                            or f"Stopped repeating '{tc.name}' to prevent an infinite tool loop."
                        ),
                        provider=brain_response.provider or self.provider.name,
                        model=last_model,
                        steps_taken=step,
                        tools_used=tools_used,
                        terminated_early=True,
                    )
                seen_calls.add(call_signature)

                result = self.registry.execute(tc.name, tc.arguments)
                tools_used.append(tc.name)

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
        try:
            summary_response = self.provider.generate(
                [
                    *working_messages,
                    ChatMessage(
                        role="user",
                        content="Maximum tool steps reached. Summarize only what you directly observed and verified.",
                    ),
                ],
                tools=None,
            )
            summary_text = summary_response.text
        except LLMProviderError:
            summary_text = ""

        return AgentRunResult(
            text=summary_text or "Reached the maximum tool execution steps for this turn.",
            provider=self.provider.name,
            model=last_model,
            steps_taken=self.max_steps,
            tools_used=tools_used,
            terminated_early=True,
        )
