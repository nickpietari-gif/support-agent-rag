"""Tests for the agent loop."""

import json
from pathlib import Path

from support_agent.agent import HANDED_OVER, TOOLS, Agent, AgentResult
from support_agent.config import Settings
from support_agent.embed import FakeEmbedder
from support_agent.index import build_index
from support_agent.kb import Chunk
from support_agent.llm import FakeLLM, LLMResponse, Message, ToolCall, ToolResult


def make_settings(tmp_path: Path) -> Settings:
    """Settings that keep every file inside `tmp_path`."""
    return Settings(
        llm_model="fake",
        embedding_model="fake",
        kb_dir=tmp_path / "kb",
        orders_file=tmp_path / "orders.csv",
        index_dir=tmp_path / "index",
        chunk_max_chars=800,
        top_k=3,
        min_score=0.35,
        max_steps=5,
        shop_name="Test Shop",
    )


def make_agent(tmp_path: Path, llm: FakeLLM) -> Agent:
    """An agent with a one-chunk index and an escalation log inside `tmp_path`."""
    settings = make_settings(tmp_path)
    chunk = Chunk(source="returns.md", heading="Returns", text="Return items within 30 days.")
    build_index([chunk], FakeEmbedder(), settings.index_dir)
    return Agent(
        llm=llm,
        embedder=FakeEmbedder(),
        settings=settings,
        escalations_log=tmp_path / "escalations.jsonl",
    )


def ask_for(name: str, **args: str) -> LLMResponse:
    """A model turn that requests one tool call."""
    return LLMResponse(tool_calls=(ToolCall(name=name, args=args, id="call-1"),))


def sent_back(llm: FakeLLM) -> ToolResult:
    """The tool result that the second model call received."""
    return llm.calls[1][1][-1].tool_results[0]


def test_direct_answer(tmp_path: Path) -> None:
    llm = FakeLLM([LLMResponse(text="Hello! How can I help?")])
    agent = Agent(llm=llm, embedder=FakeEmbedder(), settings=make_settings(tmp_path))

    result = agent.run("Hi")

    assert result == AgentResult(answer="Hello! How can I help?", steps=1, escalated=False)
    system, messages, tools = llm.calls[0]
    assert "Test Shop" in system
    assert messages == [Message(role="user", text="Hi")]
    assert tools == TOOLS


def test_one_tool_call_then_answer(tmp_path: Path) -> None:
    llm = FakeLLM(
        [
            ask_for("search_kb", query="return items within 30 days"),
            LLMResponse(text="You have 30 days to return items."),
        ]
    )

    result = make_agent(tmp_path, llm).run("Can I return this?")

    assert result == AgentResult("You have 30 days to return items.", steps=2, escalated=False)
    tool_result = sent_back(llm)
    assert (tool_result.name, tool_result.id) == ("search_kb", "call-1")
    assert tool_result.result["found"] is True
    assert tool_result.result["chunks"][0]["source"] == "returns.md"


def test_low_score_search_is_not_found_and_offers_human(tmp_path: Path) -> None:
    offer = "I don't have that information. Shall I connect you with a human?"
    llm = FakeLLM([ask_for("search_kb", query="giraffe"), LLMResponse(text=offer)])

    result = make_agent(tmp_path, llm).run("Do you sell giraffes?")

    assert sent_back(llm).result == {"found": False, "chunks": []}
    # The offer itself is the model's job, so check that the prompt asks for it.
    assert "offer to connect the customer with a human" in llm.calls[1][0]
    assert result == AgentResult(offer, steps=2, escalated=False)


def test_max_steps_reached_escalates(tmp_path: Path) -> None:
    llm = FakeLLM([ask_for("search_kb", query="returns")] * 5)
    agent = make_agent(tmp_path, llm)

    result = agent.run("Where is my parcel?")

    assert result == AgentResult(HANDED_OVER, steps=5, escalated=True)
    assert len(llm.calls) == 5
    log = agent.escalations_log.read_text(encoding="utf-8").splitlines()
    assert len(log) == 1
    assert "Where is my parcel?" in json.loads(log[0])["summary"]


def test_unknown_tool_name_is_reported_to_model(tmp_path: Path) -> None:
    llm = FakeLLM([ask_for("delete_order"), LLMResponse(text="I cannot do that.")])

    result = make_agent(tmp_path, llm).run("Delete my order")

    assert sent_back(llm).result == {"error": "Unknown tool: delete_order"}
    assert result == AgentResult("I cannot do that.", steps=2, escalated=False)
