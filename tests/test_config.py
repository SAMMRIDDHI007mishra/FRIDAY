"""Regression tests for configuration loading and saving."""

import json
from pathlib import Path

from config import DEFAULT_CONFIG, load_config, save_config


def test_load_config_returns_defaults_when_missing(tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"

    loaded = load_config(config_file)

    assert loaded == DEFAULT_CONFIG


def test_load_config_merges_missing_keys_with_defaults(tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"assistant_name": "JARVIS"}), encoding="utf-8")

    loaded = load_config(config_file)

    assert loaded["assistant_name"] == "JARVIS"
    assert loaded["user_name"] == DEFAULT_CONFIG["user_name"]
    assert loaded["personality"] == DEFAULT_CONFIG["personality"]


def test_load_config_handles_corrupt_json_gracefully(tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text("{not valid json", encoding="utf-8")

    loaded = load_config(config_file)

    assert loaded == DEFAULT_CONFIG


def test_save_and_load_config_round_trip(tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    custom = {
        "assistant_name": "FRIDAY",
        "user_name": "Samriddhi",
        "personality": "concise",
    }

    save_config(custom, config_file)
    loaded = load_config(config_file)

    assert loaded == custom
