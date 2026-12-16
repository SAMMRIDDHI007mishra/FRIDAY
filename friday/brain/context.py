"""Bounded short-term conversation context management."""

from __future__ import annotations

from collections import deque

from friday.brain.base import ChatMessage


class ConversationContext:
    """Maintains a bounded sliding window of recent messages separate from long-term memory."""

    def __init__(self, max_messages: int = 20) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2.")
        self.max_messages = max_messages
        self._messages: deque[ChatMessage] = deque(maxlen=max_messages)

    def add_user_message(self, content: str) -> ChatMessage:
        """Append a user message to short-term context."""
        msg = ChatMessage(role="user", content=content)
        self._messages.append(msg)
        return msg

    def add_assistant_message(
        self,
        content: str,
        tool_calls: tuple = (),
    ) -> ChatMessage:
        """Append an assistant message to short-term context."""
        msg = ChatMessage(role="assistant", content=content, tool_calls=tool_calls)
        self._messages.append(msg)
        return msg

    def add_tool_result(self, tool_name: str, tool_call_id: str, content: str) -> ChatMessage:
        """Append a tool execution result to short-term context."""
        msg = ChatMessage(
            role="tool",
            content=content,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
        )
        self._messages.append(msg)
        return msg

    def get_messages(self, system_prompt: str | None = None) -> list[ChatMessage]:
        """Return messages formatted for an LLMProvider, optionally prefixed with a system prompt."""
        history = list(self._messages)
        if system_prompt:
            return [ChatMessage(role="system", content=system_prompt), *history]
        return history

    def clear(self) -> None:
        """Reset short-term conversation history."""
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)
