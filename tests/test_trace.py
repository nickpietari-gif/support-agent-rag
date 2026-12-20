"""Tests for the trace log of the agent loop."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from support_agent.llm import FakeLLM, LLMResponse
from tests.test_agent import ask_for, make_agent

API_KEY = "test-gemini-key"
BOT_TOKEN = "test-bot-token"


def read_trace(path: Path) -> list[dict[str, Any]]:
    """Parse the JSON lines of a trace log."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_step_is_appended(tmp_path: Path) -> None:
    llm = FakeLLM(
        [
            ask_for("search_kb", query="return items within 30 days"),
            LLMResponse(text="30 days."),
            LLMResponse(text="Hello!"),
        ]
    )
    agent = make_agent(tmp_path, llm)

    agent.run("Can I return this?")
    agent.run("Hi")

    first, second, third = read_trace(agent.traces_log)
    assert [first["step"], second["step"], third["step"]] == [1, 2, 1]
    assert first["run_id"] == second["run_id"] != third["run_id"]
    assert first["tool_calls"] == [
        {"name": "search_kb", "args": {"query": "return items within 30 days"}}
    ]
    assert first["tool_results"][0]["result"]["found"] is True
    assert second["reply"] == "30 days."
    assert third["question"] == "Hi"


def test_emails_are_masked_everywhere(tmp_path: Path) -> None:
    email = "maria.o'neil+shop@example.com"
    llm = FakeLLM(
        [
            ask_for("get_order_status", order_id="A1", email=email),
            LLMResponse(text=f"No order found for {email}."),
        ]
    )
    agent = make_agent(tmp_path, llm)
    agent.settings.orders_file.write_text("order_id,email,status\n", encoding="utf-8")

    agent.run(f"Where is order A1? My email is {email}")

    text = agent.traces_log.read_text(encoding="utf-8")
    assert "maria" not in text and "neil" not in text
    first, second = read_trace(agent.traces_log)
    assert first["tool_calls"][0]["args"]["email"] == "m***@example.com"
    assert second["reply"] == "No order found for m***@example.com."


def test_keys_are_not_logged(tmp_path: Path) -> None:
    pasted = ["AIza" + "x" * 35, "123456789:" + "y" * 35]
    llm = FakeLLM([LLMResponse(text=f"You sent {API_KEY} and {BOT_TOKEN}.")])
    agent = make_agent(tmp_path, llm)
    agent.settings = replace(agent.settings, gemini_api_key=API_KEY, telegram_bot_token=BOT_TOKEN)

    agent.run(f"My keys: {pasted[0]} {pasted[1]}")

    record = read_trace(agent.traces_log)[0]
    assert record["question"] == "My keys: [key] [key]"
    assert record["reply"] == "You sent [key] and [key]."


def test_forced_escalation_is_traced(tmp_path: Path) -> None:
    llm = FakeLLM([ask_for("search_kb", query="returns")] * 5)
    agent = make_agent(tmp_path, llm)

    agent.run("Help bob@example.com")

    records = read_trace(agent.traces_log)
    assert len(records) == 6
    assert records[-1]["tool_calls"][0]["name"] == "escalate_to_human"
    assert records[-1]["tool_results"][0]["result"] == {"ok": True, "mode": "dry-run"}
    assert "bob@" not in agent.traces_log.read_text(encoding="utf-8")
