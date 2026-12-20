"""Load non-secret settings from JSON and secrets from the environment or `.env`."""

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import dotenv_values


class ConfigError(Exception):
    """Raised when the configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Typed application settings."""

    llm_model: str
    embedding_model: str
    kb_dir: Path
    orders_file: Path
    index_dir: Path
    chunk_max_chars: int
    top_k: int
    min_score: float
    max_steps: int
    shop_name: str
    gemini_api_key: str | None = field(default=None, repr=False)
    telegram_bot_token: str | None = field(default=None, repr=False)
    telegram_chat_id: str | None = field(default=None, repr=False)

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key, or fail if it is not set."""
        if not self.gemini_api_key:
            raise ConfigError("GEMINI_API_KEY is not set: add it to .env or the environment")
        return self.gemini_api_key


def _read_config(path: Path) -> dict:
    """Read the JSON config file."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file {path}: {exc}") from exc


def load_settings(
    config_path: Path = Path("config/config.json"),
    env_file: Path = Path(".env"),
) -> Settings:
    """Build `Settings`; environment variables take priority over `.env`."""
    data = _read_config(config_path)
    secrets = ("gemini_api_key", "telegram_bot_token", "telegram_chat_id")
    keys = {f.name: f.type for f in fields(Settings) if f.name not in secrets}
    missing = [key for key in keys if key not in data]
    if missing:
        raise ConfigError(f"Missing keys in {config_path}: {', '.join(missing)}")
    env = {**dotenv_values(env_file), **os.environ}
    values = {key: cast(data[key]) for key, cast in keys.items()}
    return Settings(**values, **{name: env.get(name.upper()) for name in secrets})
