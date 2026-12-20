"""Tests for the agent loop."""

from pathlib import Path

from support_agent.agent import TOOLS, Agent, AgentResult
from support_agent.config import Settings
from support_agent.embed import FakeEmbedder
from support_agent.llm import FakeLLM, LLMResponse, Message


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


def test_direct_answer(tmp_path: Path) -> None:
    llm = FakeLLM([LLMResponse(text="Hello! How can I help?")])
    agent = Agent(llm=llm, embedder=FakeEmbedder(), settings=make_settings(tmp_path))

    result = agent.run("Hi")

    assert result == AgentResult(answer="Hello! How can I help?", steps=1, escalated=False)
    system, messages, tools = llm.calls[0]
    assert "Test Shop" in system
    assert messages == [Message(role="user", text="Hi")]
    assert tools == TOOLS
