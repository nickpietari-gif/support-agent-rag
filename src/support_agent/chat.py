"""Chat with the support agent in the terminal."""

import sys

import httpx
from google.genai.errors import APIError

from support_agent.agent import Agent
from support_agent.config import ConfigError, Settings, load_settings
from support_agent.embed import FastEmbedder
from support_agent.index import IndexStoreError
from support_agent.llm import GeminiLLM

EXIT_COMMAND = "exit"


def build_agent(settings: Settings) -> Agent:
    """Create the agent with the real model and embedder."""
    llm = GeminiLLM(settings.require_gemini_api_key(), settings.llm_model)
    return Agent(llm, FastEmbedder(settings.embedding_model), settings)


def chat(agent: Agent) -> None:
    """Answer questions one by one until `exit`, Ctrl-D or Ctrl-C."""
    print(f"{agent.settings.shop_name} support. Type '{EXIT_COMMAND}' to quit.")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() == EXIT_COMMAND:
            return
        if not question:
            continue
        try:
            answer = agent.run(question).answer
        except (APIError, httpx.HTTPError) as exc:
            print(f"Could not reach the model, please try again: {exc}")
            continue
        print(f"Agent: {answer}")


def main() -> None:
    """Load the settings and start the chat."""
    try:
        chat(build_agent(load_settings()))
    except (ConfigError, IndexStoreError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
