"""Tests for the agent tools."""

from pathlib import Path

from support_agent.tools import get_order_status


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
