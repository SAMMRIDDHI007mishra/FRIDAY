"""Tests for FRIDAY's AI brain abstraction, providers, context, and engine integration."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from friday import FridayEngine
from friday.brain import (
    BrainResponse,
    ChatMessage,
    ConversationContext,
    GeminiProvider,
    LLMProvider,
    LLMProviderError,
    OllamaProvider,
    ToolCall,
    build_system_prompt,
)
from memory import remember


class RecordingMockProvider(LLMProvider):
    """Test double that records incoming messages and returns canned responses."""

    def __init__(self, reply: str = "Mock reply", fail: bool = False) -> None:
        self.reply = reply
        self.fail = fail
        self.recorded_calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return "mock"

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
    ) -> BrainResponse:
        self.recorded_calls.append(messages)
        if self.fail:
            raise LLMProviderError("Simulated network failure")
        return BrainResponse(text=self.reply, provider=self.name, model="mock-1")


def test_build_system_prompt_reflects_personality_and_memories() -> None:
    prompt = build_system_prompt(
        assistant_name="FRIDAY",
        user_name="Samriddhi",
        personality="concise",
        memories={"favorite color": "blue"},
    )

    assert "FRIDAY" in prompt
    assert "Samriddhi" in prompt
    assert "Direct, crisp, and minimal" in prompt
    assert "favorite color: blue" in prompt


def test_conversation_context_respects_max_messages() -> None:
    ctx = ConversationContext(max_messages=3)
    ctx.add_user_message("one")
    ctx.add_assistant_message("two")
    ctx.add_user_message("three")
    ctx.add_assistant_message("four")

    msgs = ctx.get_messages(system_prompt="SYS")
    assert len(msgs) == 4
    assert msgs[0].role == "system"
    assert [m.content for m in msgs[1:]] == ["two", "three", "four"]


def test_gemini_provider_formats_request_and_parses_response() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Good morning, Samriddhi."},
                                {
                                    "functionCall": {
                                        "name": "get_time",
                                        "args": {"timezone": "local"},
                                    }
                                },
                            ]
                        }
                    }
                ]
            },
        )

    provider = GeminiProvider(
        api_key="test-secret-key",
        model="gemini-2.5-flash",
        transport=httpx.MockTransport(handler),
    )

    assert provider.is_available() is True
    response = provider.generate(
        [
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="What time is it?"),
        ]
    )

    assert captured["headers"]["x-goog-api-key"] == "test-secret-key"
    assert "test-secret-key" not in captured["url"]
    assert captured["body"]["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert response.text == "Good morning, Samriddhi."
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "get_time"
    assert response.tool_calls[0].arguments == {"timezone": "local"}


def test_gemini_provider_raises_on_http_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "API key not valid"}})

    provider = GeminiProvider(api_key="bad-key", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMProviderError, match="401"):
        provider.generate([ChatMessage(role="user", content="hi")])


def test_ollama_provider_availability_and_generate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "Hello from Ollama"}})
        return httpx.Response(404)

    provider = OllamaProvider(transport=httpx.MockTransport(handler))
    assert provider.is_available() is True
    res = provider.generate([ChatMessage(role="user", content="Hello")])
    assert res.text == "Hello from Ollama"
    assert res.provider == "ollama"


def test_engine_routes_natural_language_through_llm_with_context_and_memory(tmp_path: Path) -> None:
    memory_file = tmp_path / "memory.json"
    remember("degree", "B.Tech CSE", memory_path=memory_file)

    mock_provider = RecordingMockProvider(reply="You should take a short break.")
    engine = FridayEngine(
        config={
            "assistant_name": "FRIDAY",
            "user_name": "Samriddhi",
            "personality": "jarvis",
        },
        config_path=tmp_path / "config.json",
        memory_path=memory_file,
        provider=mock_provider,
    )

    res1 = engine.process_command("I'm getting tired.")
    assert res1.intent == "llm"
    assert res1.provider == "mock"
    assert res1.text == "You should take a short break."

    res2 = engine.process_command("What did I just say?")
    assert res2.intent == "llm"

    second_call_messages = mock_provider.recorded_calls[1]
    assert second_call_messages[0].role == "system"
    assert "Tony Stark" in second_call_messages[0].content
    assert "degree: B.Tech CSE" in second_call_messages[0].content
    assert any(m.content == "I'm getting tired." for m in second_call_messages)


def test_engine_falls_back_to_rules_when_llm_fails(tmp_path: Path) -> None:
    failing_provider = RecordingMockProvider(fail=True)
    engine = FridayEngine(
        config={
            "assistant_name": "FRIDAY",
            "user_name": "Samriddhi",
            "personality": "friendly",
        },
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        provider=failing_provider,
    )

    res_greet = engine.process_command("hello")
    assert res_greet.intent == "greeting"
    assert res_greet.text == "Hello! How are you?"
    assert res_greet.provider == "rules"

    res_unknown = engine.process_command("tell me something complex")
    assert res_unknown.intent == "unknown"
    assert res_unknown.provider == "rules"


def test_gemini_groups_consecutive_tool_responses_into_one_turn() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Done."}]}}]},
        )

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    provider.generate(
        [
            ChatMessage(role="user", content="check time and date"),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=(
                    ToolCall(id="1", name="get_current_time", arguments={}),
                    ToolCall(id="2", name="get_current_date", arguments={}),
                ),
            ),
            ChatMessage(role="tool", tool_name="get_current_time", tool_call_id="1", content="10:00 AM"),
            ChatMessage(role="tool", tool_name="get_current_date", tool_call_id="2", content="16 Dec 2026"),
        ]
    )

    contents = captured["body"]["contents"]
    assert contents[-1]["role"] == "user"
    assert len(contents[-1]["parts"]) == 2


def test_engine_routes_greetings_and_help_through_llm_and_surfaces_errors(tmp_path: Path) -> None:
    mock_provider = RecordingMockProvider(reply="At your service, Samriddhi.")
    engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friday"},
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        provider=mock_provider,
    )

    r1 = engine.process_command("Hello FRIDAY.")
    r2 = engine.process_command("What can you do?")
    r3 = engine.process_command("Are you alone?")

    assert r1.provider == "mock"
    assert r2.provider == "mock"
    assert r3.provider == "mock"
    assert len(mock_provider.recorded_calls) == 3
    assert engine.brain_status()["fallback_active"] is False

    failing = RecordingMockProvider(fail=True)
    err_engine = FridayEngine(
        config={"assistant_name": "FRIDAY", "user_name": "Samriddhi", "personality": "friday"},
        config_path=tmp_path / "config2.json",
        memory_path=tmp_path / "memory2.json",
        provider=failing,
    )
    err_res = err_engine.process_command("Are you alone?")
    assert err_res.provider == "rules"
    assert err_res.error is not None
    assert "Simulated network failure" in err_res.text
    assert err_engine.brain_status()["fallback_active"] is True


def test_gemini_provider_never_exposes_api_key_in_errors() -> None:
    secret = "AIzaSySecretKeyNeverLeak12345"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": f"Invalid key {secret}"}})

    provider = GeminiProvider(api_key=secret, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate([ChatMessage(role="user", content="hi")])

    assert secret not in str(exc_info.value)
    assert secret not in (provider.last_error or "")
    assert "[REDACTED]" in (provider.last_error or "")
