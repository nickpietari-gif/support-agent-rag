"""Tools the support agent can call."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from support_agent.embed import Embedder
from support_agent.index import search

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
ESCALATIONS_LOG = Path("logs/escalations.jsonl")


def search_kb(
    query: str, *, embedder: Embedder, index_dir: Path, top_k: int, min_score: float
) -> dict[str, Any]:
    """Return the knowledge-base chunks that score at least `min_score`."""
    chunks = [
        {"source": hit.chunk.source, "heading": hit.chunk.heading, "text": hit.chunk.text}
        for hit in search(query, top_k, embedder, index_dir)
        if hit.score >= min_score
    ]
    return {"found": bool(chunks), "chunks": chunks}


def get_order_status(order_id: str, email: str, *, orders_file: Path) -> dict[str, str | bool]:
    """Return the order's status, only if both the order id and the email match.

    A wrong email and an unknown order give the same result, so nothing leaks.
    """
    wanted_email = email.strip().casefold()
    with orders_file.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["order_id"] == order_id and row["email"].strip().casefold() == wanted_email:
                details = {key: value for key, value in row.items() if key != "email"}
                return {"found": True, **details}
    return {"found": False}


def escalate_to_human(
    summary: str,
    contact: str,
    *,
    bot_token: str | None,
    chat_id: str | None,
    log_file: Path = ESCALATIONS_LOG,
) -> dict[str, str | bool]:
    """Hand the case to a human through Telegram.

    Without a bot token or chat id, the case is only appended to `log_file` (dry-run).
    Network and Telegram errors give `ok: False` instead of raising.
    """
    if not bot_token or not chat_id:
        _log_escalation(summary, contact, log_file)
        return {"ok": True, "mode": "dry-run"}
    text = f"Escalation\nContact: {contact}\n{summary}"
    return {"ok": _send_telegram(text, bot_token, chat_id), "mode": "telegram"}


def _send_telegram(text: str, bot_token: str, chat_id: str) -> bool:
    """Send a message with the Bot API and report whether Telegram accepted it."""
    try:
        response = httpx.post(
            TELEGRAM_URL.format(token=bot_token),
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
    except httpx.HTTPError:
        return False
    return response.is_success


def _log_escalation(summary: str, contact: str, log_file: Path) -> None:
    """Append one escalation as a JSON line."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "contact": contact,
    }
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
