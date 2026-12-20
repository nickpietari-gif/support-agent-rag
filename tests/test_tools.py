"""Tests for the agent tools."""

import json
from pathlib import Path

import pytest

from support_agent.tools import escalate_to_human, get_order_status


@pytest.fixture
def orders_file(tmp_path: Path) -> Path:
    """Write a one-order CSV file and return its path."""
    path = tmp_path / "orders.csv"
    path.write_text(
        "order_id,email,status,items,total_usd,updated\n"
        "BP-1,buyer@example.com,shipped,Phone case,19.90,2026-12-10\n",
        encoding="utf-8",
    )
    return path


def test_get_order_status_returns_details_when_id_and_email_match(tmp_path: Path) -> None:
    orders_file = tmp_path / "orders.csv"
    orders_file.write_text(
        "order_id,email,status,items,total_usd,updated\n"
        "BP-1,buyer@example.com,shipped,Phone case,19.90,2026-12-10\n",
        encoding="utf-8",
    )

    result = get_order_status("BP-1", "buyer@example.com", orders_file=orders_file)

    assert result == {
        "found": True,
        "order_id": "BP-1",
        "status": "shipped",
        "items": "Phone case",
        "total_usd": "19.90",
        "updated": "2026-12-10",
    }


@pytest.mark.parametrize(
    ("order_id", "email"),
    [("BP-1", "other@example.com"), ("BP-2", "buyer@example.com")],
    ids=["wrong-email", "unknown-id"],
)
def test_get_order_status_hides_why_an_order_was_not_found(
    orders_file: Path, order_id: str, email: str
) -> None:
    result = get_order_status(order_id, email, orders_file=orders_file)

    assert result == {"found": False}


@pytest.mark.parametrize("order_id", ["", "1", "BP-", "BP-1,buyer@example.com", "BP-1\nBP-1"])
def test_get_order_status_does_not_match_malformed_id(orders_file: Path, order_id: str) -> None:
    result = get_order_status(order_id, "buyer@example.com", orders_file=orders_file)

    assert result == {"found": False}


def test_get_order_status_ignores_email_spaces_and_capitals(orders_file: Path) -> None:
    result = get_order_status("BP-1", "  Buyer@Example.COM ", orders_file=orders_file)

    assert result["found"] is True


def test_escalate_to_human_without_token_writes_to_log(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "escalations.jsonl"

    result = escalate_to_human(
        "Refund over $100", "buyer@example.com", bot_token=None, chat_id=None, log_file=log_file
    )

    record = json.loads(log_file.read_text(encoding="utf-8"))
    assert result == {"ok": True, "mode": "dry-run"}
    assert (record["summary"], record["contact"]) == ("Refund over $100", "buyer@example.com")
