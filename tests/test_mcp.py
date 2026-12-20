"""Tests for the MCP server."""

import asyncio
from pathlib import Path

from support_agent.config import Settings
from support_agent.embed import FakeEmbedder
from support_agent.mcp_server import create_server


def make_settings(tmp_path: Path) -> Settings:
    """Settings that point into a temporary folder and hold no secrets."""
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


def test_server_lists_the_tools_with_parameter_names(tmp_path: Path) -> None:
    server = create_server(make_settings(tmp_path), FakeEmbedder())

    listed = asyncio.run(server.list_tools())

    parameters = {tool.name: set(tool.input_schema["properties"]) for tool in listed}
    assert parameters == {
        "search_kb": {"query"},
        "get_order_status": {"order_id", "email"},
        "escalate_to_human": {"summary", "contact"},
    }
