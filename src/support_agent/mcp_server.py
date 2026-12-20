"""Expose the support tools to MCP clients over stdio."""

import sys
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from support_agent import tools
from support_agent.config import ConfigError, Settings, load_settings
from support_agent.embed import Embedder, FastEmbedder


def create_server(
    settings: Settings,
    embedder: Embedder,
    escalations_log: Path = tools.ESCALATIONS_LOG,
) -> MCPServer:
    """Build the MCP server with the three support tools."""
    server = MCPServer("support-agent")

    @server.tool()
    def search_kb(query: str) -> dict[str, Any]:
        """Search the shop's knowledge base."""
        return tools.search_kb(
            query,
            embedder=embedder,
            index_dir=settings.index_dir,
            top_k=settings.top_k,
            min_score=settings.min_score,
        )

    @server.tool()
    def get_order_status(order_id: str, email: str) -> dict[str, str | bool]:
        """Get the status of an order. The order id and email must match."""
        return tools.get_order_status(order_id, email, orders_file=settings.orders_file)

    @server.tool()
    def escalate_to_human(summary: str, contact: str) -> dict[str, str | bool]:
        """Hand the case to a human colleague."""
        return tools.escalate_to_human(
            summary,
            contact,
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            log_file=escalations_log,
        )

    return server


def main() -> None:
    """Load the settings and serve over stdio."""
    try:
        settings = load_settings()
    except ConfigError as exc:
        sys.exit(f"Error: {exc}")
    create_server(settings, FastEmbedder(settings.embedding_model)).run()


if __name__ == "__main__":
    main()
