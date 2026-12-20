"""Tests for `escalate_to_human` with a mocked Telegram API."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from support_agent.tools import TELEGRAM_URL, escalate_to_human

TOKEN = "test-token"
CHAT_ID = "42"


def _escalate(log_file: Path) -> dict[str, str | bool]:
    """Escalate a sample case with Telegram configured."""
    return escalate_to_human(
        "Refund over $100",
        "ann@example.com",
        bot_token=TOKEN,
        chat_id=CHAT_ID,
        log_file=log_file,
    )


def _mock_post(monkeypatch: pytest.MonkeyPatch, **behaviour: object) -> Mock:
    """Replace `httpx.post` with a mock."""
    post = Mock(**behaviour)
    monkeypatch.setattr(httpx, "post", post)
    return post


def _response(status: int) -> httpx.Response:
    """Build a Bot API response with the given status."""
    return httpx.Response(status, request=httpx.Request("POST", "https://api.telegram.org"))


def test_success_sends_message(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    post = _mock_post(monkeypatch, return_value=_response(200))
    log_file = tmp_path / "escalations.jsonl"

    assert _escalate(log_file) == {"ok": True, "mode": "telegram"}
    post.assert_called_once_with(
        TELEGRAM_URL.format(token=TOKEN),
        json={
            "chat_id": CHAT_ID,
            "text": "Escalation\nContact: ann@example.com\nRefund over $100",
        },
        timeout=10,
    )
    assert not log_file.exists()


@pytest.mark.parametrize(
    "behaviour",
    [
        {"return_value": _response(400)},
        {"return_value": _response(500)},
        {"side_effect": httpx.ConnectTimeout("timed out")},
        {"side_effect": httpx.ReadTimeout("timed out")},
    ],
    ids=["bad-request", "server-error", "connect-timeout", "read-timeout"],
)
def test_failure_returns_not_ok(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, behaviour: dict[str, object]
) -> None:
    _mock_post(monkeypatch, **behaviour)

    assert _escalate(tmp_path / "escalations.jsonl") == {"ok": False, "mode": "telegram"}


def test_dry_run_appends_one_json_line_per_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    post = _mock_post(monkeypatch)
    log_file = tmp_path / "logs" / "escalations.jsonl"

    for summary in ("First case", "Второй случай"):
        escalate_to_human(
            summary, "ann@example.com", bot_token=None, chat_id=None, log_file=log_file
        )

    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [record["summary"] for record in records] == ["First case", "Второй случай"]
    for record in records:
        assert set(record) == {"time", "summary", "contact"}
        assert record["contact"] == "ann@example.com"
        assert datetime.fromisoformat(record["time"]).utcoffset() is not None
    post.assert_not_called()
