"""Tests for settings loading."""

import json
from pathlib import Path

import pytest

from support_agent.config import ConfigError, load_settings

CONFIG = {
    "llm_model": "test-llm",
    "embedding_model": "test-embed",
    "kb_dir": "data/kb",
    "orders_file": "data/orders.csv",
    "index_dir": "data/index",
    "chunk_max_chars": 800,
    "top_k": 3,
    "min_score": 0.35,
    "max_steps": 5,
    "shop_name": "Test Shop",
}


def write_config(tmp_path: Path, data: dict) -> Path:
    """Write `data` as a JSON config file and return its path."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


def test_load_settings_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = write_config(tmp_path, CONFIG)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=fake-key\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = load_settings(config_path, env_file)

    assert settings.kb_dir == Path("data/kb")
    assert settings.min_score == 0.35
    assert settings.require_gemini_api_key() == "fake-key"


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found"):
        load_settings(tmp_path / "absent.json", tmp_path / ".env")


def test_missing_required_key(tmp_path: Path) -> None:
    data = {key: value for key, value in CONFIG.items() if key != "top_k"}

    with pytest.raises(ConfigError, match="Missing keys .*top_k"):
        load_settings(write_config(tmp_path, data), tmp_path / ".env")


def test_invalid_json(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ConfigError, match="Invalid JSON"):
        load_settings(config_path, tmp_path / ".env")


def test_missing_api_key_fails_only_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = load_settings(write_config(tmp_path, CONFIG), tmp_path / "absent.env")

    with pytest.raises(ConfigError, match="GEMINI_API_KEY is not set"):
        settings.require_gemini_api_key()
