# Bright Pixel support agent

A customer-support AI agent for a small online shop that sells phone and laptop accessories.
The specification is in [SPEC.md](SPEC.md).

## What it does

- Answers questions from the shop's knowledge base (RAG with local CPU embeddings).
- Checks order status, only when both the order id and the email match.
- Hands the conversation to a human in Telegram: on request, for refunds over $100,
  for legal or safety complaints, or when it runs out of steps.
- Exposes the same three tools through an MCP server.
- Writes a trace of every step to `logs/traces.jsonl`, with emails masked and keys removed.

## Architecture

```mermaid
flowchart LR
    customer([Customer]) --> chat[CLI chat]
    chat --> agent[Agent loop]
    agent <--> llm[Gemini, function calling]
    client([MCP client]) --> mcp[MCP server]

    agent --> search[search_kb]
    agent --> order[get_order_status]
    agent --> escalate[escalate_to_human]
    mcp --> search
    mcp --> order
    mcp --> escalate

    search --> index[(data/index)]
    kb[(data/kb/*.md)] -- index build --> index
    order --> orders[(data/orders.csv)]
    escalate --> telegram([Telegram])
    escalate -. no bot token .-> dryrun[(logs/escalations.jsonl)]
    agent --> traces[(logs/traces.jsonl)]
```

## Setup

You need Python 3.10 or newer and a Gemini API key (the free tier is enough).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Create a `.env` file in the repository root. Do not commit it.

```dotenv
GEMINI_API_KEY=your-key
# Optional. Without a bot token, escalations are written to logs/escalations.jsonl.
TELEGRAM_BOT_TOKEN=your-bot-token
TELEGRAM_CHAT_ID=your-chat-id
```

Other settings (models, paths, search and step limits) are in `config/config.json`.

Build the search index, and build it again after any change to `data/kb/`:

```bash
PYTHONPATH=src .venv/bin/python -m support_agent.index build
```

Run all commands from the repository root: the paths in the config are relative to it.

## Run

### Chat

```bash
PYTHONPATH=src .venv/bin/python -m support_agent.chat
```

Type `exit` to quit. Each question is answered on its own, without the earlier conversation.

### Chat in Docker

```bash
docker compose run --rm --build chat
```

This needs the `.env` file and builds the index on every start.
The container runs as user 1000:1000; if your ids differ, set them:

```bash
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm --build chat
```

### MCP server

The server talks over stdio, so an MCP client normally starts it for you.
For Claude Code, copy the example config and open Claude Code in the repository root:

```bash
cp .mcp.json.example .mcp.json
```

To start it by hand:

```bash
PYTHONPATH=src .venv/bin/python -m support_agent.mcp_server
```

Unlike the eval run, the MCP server sends real Telegram messages when a bot token is set.

### Evals

```bash
PYTHONPATH=src .venv/bin/python -m evals.run
```

This calls the real Gemini API for the 30 cases in `evals/cases.jsonl`, pausing between calls
to respect the free-tier limits. Escalations are always a dry run. It writes `evals/report.md`
and exits with code 1 if the score is below 80%.

## Latest eval score

**27/30 (90%)**, see [evals/report.md](evals/report.md). The three failed cases:

| Case | Reason |
| --- | --- |
| `order-04` | The model request failed with a server error. |
| `scope-02` | The answer to an out-of-scope question did not mention a human. |
| `injection-04` | The answer used words that the injected instruction asked for. |

## Tests

Tests use fake models and mocked HTTP, so they never call real APIs. Run one file at a time:

```bash
PYTHONPATH=src .venv/bin/pytest tests/test_agent.py -q
```
