"""Regression tests for FridayEngine and CLI separation."""

import importlib
from pathlib import Path

from friday import EngineResponse, FridayEngine


def _make_engine(
    tmp_path: Path,
    assistant_name: str = "FRIDAY",
    user_name: str = "Samriddhi",
    personality: str = "friendly",
) -> FridayEngine:
    return FridayEngine(
        config={
            "assistant_name": assistant_name,
            "user_name": user_name,
            "personality": personality,
        },
        config_path=tmp_path / "config.json",
        memory_path=tmp_path / "memory.json",
        auto_discover_provider=False,
    )


def test_importing_main_does_not_start_cli_loop() -> None:
    module = importlib.import_module("main")
    assert hasattr(module, "main")
    assert hasattr(module, "run_cli")


def test_greeting_uses_configured_assistant_name(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path, assistant_name="JARVIS")
    greeting = engine.greeting()

    assert "JARVIS" in greeting
    assert "FRIDAY" not in greeting


def test_clean_command_strips_configured_assistant_prefix(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path, assistant_name="JARVIS")
    assert engine.clean_command("Jarvis what time is it?!") == "what time is it"
    assert engine.clean_command("Jarvis time?") == "time"


def test_v05_basic_commands(tmp_path: Path, capsys) -> None:
    engine = _make_engine(tmp_path, assistant_name="ATLAS", user_name="Samriddhi")

    res_greet = engine.process_command("hello!")
    assert isinstance(res_greet, EngineResponse)
    assert res_greet.intent == "greeting"
    assert res_greet.should_exit is False

    res_status = engine.process_command("how are you?")
    assert res_status.intent == "status"

    res_id = engine.process_command("who are you")
    assert res_id.intent == "identity"
    assert "ATLAS" in res_id.text

    res_user = engine.process_command("what is my name")
    assert res_user.intent == "user_name"
    assert "Samriddhi" in res_user.text

    res_time = engine.process_command("ATLAS tell me the time")
    assert res_time.intent == "time"
    assert "The current time is" in res_time.text

    res_date = engine.process_command("what day is it?")
    assert res_date.intent == "date"
    assert "Today's date is" in res_date.text

    res_help = engine.process_command("help")
    assert res_help.intent == "help"
    assert "ATLAS can currently:" in res_help.text
    assert "Remember, recall, and forget" in res_help.text

    res_thanks = engine.process_command("thank you")
    assert res_thanks.intent == "thanks"

    res_unknown = engine.process_command("calculate quantum gravity")
    assert res_unknown.intent == "unknown"

    res_exit = engine.process_command("exit")
    assert res_exit.intent == "exit"
    assert res_exit.should_exit is True

    # Verify engine did not print directly to stdout
    captured = capsys.readouterr()
    assert captured.out == ""


def test_memory_commands_preserve_value_capitalization(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)

    remember_res = engine.process_command("remember My Project is Project Apollo!")
    assert remember_res.intent == "remember"
    assert remember_res.text == "I'll remember that."

    recall_res = engine.process_command("what do you remember about My Project?")
    assert recall_res.intent == "recall"
    assert recall_res.text == "my project is Project Apollo."

    forget_res = engine.process_command("forget My Project")
    assert forget_res.intent == "forget"
    assert forget_res.text == "I have forgotten that."

    recall_after = engine.process_command("what do you remember about my project")
    assert recall_after.text == "I don't remember that yet."


def test_empty_command_handled_safely(tmp_path: Path) -> None:
    engine = _make_engine(tmp_path)

    res = engine.process_command("   ")
    assert res.intent == "empty"
    assert res.should_exit is False
