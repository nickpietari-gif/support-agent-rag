"""Tests for settings loading."""

import json
from pathlib import Path

import pytest

from support_agent.config import load_settings


def test_load_settings_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {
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
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=fake-key\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = load_settings(config_path, env_file)

    assert settings.kb_dir == Path("data/kb")
    assert settings.min_score == 0.35
    assert settings.require_gemini_api_key() == "fake-key"
