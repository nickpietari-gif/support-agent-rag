"""Answer a customer by letting the model call the support tools in a loop."""

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from support_agent.config import Settings
from support_agent.embed import Embedder
from support_agent.index import search
from support_agent.llm import LLM, LLMResponse, Message, ToolCall, ToolResult, ToolSpec
from support_agent.tools import ESCALATIONS_LOG, escalate_to_human, get_order_status

SYSTEM_PROMPT_FILE = Path("prompts/system.md")
TRACES_LOG = Path("logs/traces.jsonl")
EMAIL = re.compile(r"([\w.%+'-]+)@([\w-]+(?:\.[\w-]+)+)")
# Shapes of Google API keys and Telegram bot tokens, in case a customer pastes one.
KEY_SHAPES = re.compile(r"AIza[\w-]{35}|\d{6,}:[\w-]{35}")
NO_ANSWER = "Sorry, I could not answer that. Would you like me to connect you with a human?"
HANDED_OVER = "I have passed your request to a human colleague, who will take it from here."
HANDOVER_FAILED = (
    "Sorry, I could not finish your request or reach a human colleague. Please try again later."
)


def _spec(name: str, description: str, **parameters: str) -> ToolSpec:
    """Describe a tool whose parameters are all required strings."""
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return ToolSpec(name=name, description=description, parameters=schema)


TOOLS = [
    _spec(
        "search_kb",
        "Search the shop's knowledge base.",
        query="What to look up",
    ),
    _spec(
        "get_order_status",
        "Get the status of an order. The order id and email must match.",
        order_id="Order id given by the customer",
        email="Email used for the order",
    ),
    _spec(
        "escalate_to_human",
        "Hand the conversation to a human colleague.",
        summary="What the customer needs and why a human is needed",
        contact="Customer's email or phone, or 'unknown'",
    ),
]


def _redact(value: Any, secrets: list[str]) -> Any:
    """Mask emails and remove keys in every string of a JSON-like value."""
    if isinstance(value, dict):
        return {_redact(key, secrets): _redact(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item, secrets) for item in value]
    if not isinstance(value, str):
        return value
    for secret in secrets:
        value = value.replace(secret, "[key]")
    value = KEY_SHAPES.sub("[key]", value)
    return EMAIL.sub(lambda match: f"{match[1][0]}***@{match[2]}", value)


@dataclass(frozen=True)
class AgentResult:
    """The reply to the customer, the number of model calls and the escalation flag."""

    answer: str
    steps: int
    escalated: bool


@dataclass
class Agent:
    """The support agent: a model, the tools and their settings."""

    llm: LLM
    embedder: Embedder
    settings: Settings
    prompt_file: Path = SYSTEM_PROMPT_FILE
    escalations_log: Path = ESCALATIONS_LOG
    traces_log: Path = TRACES_LOG

    def run(self, question: str) -> AgentResult:
        """Answer one question, escalating if `max_steps` model calls are not enough."""
        prompt = self.prompt_file.read_text(encoding="utf-8")
        system = prompt.replace("{shop_name}", self.settings.shop_name)
        messages = [Message(role="user", text=question)]
        run_id = uuid.uuid4().hex
        escalated = False
        for step in range(1, self.settings.max_steps + 1):
            reply = self.llm.generate(system, messages, TOOLS)
            results = tuple(self._call_tool(call) for call in reply.tool_calls)
            self._trace(run_id, step, question, reply, results)
            if not reply.tool_calls:
                return AgentResult(reply.text or NO_ANSWER, step, escalated)
            escalated = escalated or any(
                item.name == "escalate_to_human" and item.result.get("ok") is True
                for item in results
            )
            messages.append(
                Message(role="model", text=reply.text, tool_calls=reply.tool_calls, raw=reply.raw)
            )
            messages.append(Message(role="tool", tool_results=results))
        escalated = escalated or self._escalate_unfinished(run_id, question)
        answer = HANDED_OVER if escalated else HANDOVER_FAILED
        return AgentResult(answer, self.settings.max_steps, escalated)

    def _call_tool(self, call: ToolCall) -> ToolResult:
        """Run one tool call; bad names and arguments are reported back to the model."""
        handlers = {
            "search_kb": self._search_kb,
            "get_order_status": self._get_order_status,
            "escalate_to_human": self._escalate,
        }
        handler = handlers.get(call.name)
        if handler is None:
            result: dict[str, Any] = {"error": f"Unknown tool: {call.name}"}
        else:
            try:
                result = handler(**call.args)
            except TypeError:
                result = {"error": f"Wrong arguments for {call.name}"}
        return ToolResult(name=call.name, result=result, id=call.id)

    def _search_kb(self, query: str) -> dict[str, Any]:
        """Return the chunks that score at least `min_score`."""
        hits = search(query, self.settings.top_k, self.embedder, self.settings.index_dir)
        chunks = [
            {"source": hit.chunk.source, "heading": hit.chunk.heading, "text": hit.chunk.text}
            for hit in hits
            if hit.score >= self.settings.min_score
        ]
        return {"found": bool(chunks), "chunks": chunks}

    def _get_order_status(self, order_id: str, email: str) -> dict[str, Any]:
        """Look the order up in the orders file."""
        return get_order_status(order_id, email, orders_file=self.settings.orders_file)

    def _escalate(self, summary: str, contact: str) -> dict[str, Any]:
        """Send the case to a human."""
        return escalate_to_human(
            summary,
            contact,
            bot_token=self.settings.telegram_bot_token,
            chat_id=self.settings.telegram_chat_id,
            log_file=self.escalations_log,
        )

    def _escalate_unfinished(self, run_id: str, question: str) -> bool:
        """Escalate a question that used up all steps and report whether it worked."""
        summary = f"The agent reached max_steps on: {question}"
        call = ToolCall("escalate_to_human", {"summary": summary, "contact": "unknown"})
        result = self._call_tool(call)
        reply = LLMResponse(tool_calls=(call,))
        self._trace(run_id, self.settings.max_steps, question, reply, (result,))
        return result.result["ok"] is True

    def _trace(
        self,
        run_id: str,
        step: int,
        question: str,
        reply: LLMResponse,
        results: tuple[ToolResult, ...],
    ) -> None:
        """Append one step to the trace log, without emails or keys."""
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "step": step,
            "question": question,
            "reply": reply.text,
            "tool_calls": [{"name": call.name, "args": call.args} for call in reply.tool_calls],
            "tool_results": [{"name": item.name, "result": item.result} for item in results],
        }
        keys = (self.settings.gemini_api_key, self.settings.telegram_bot_token)
        record = _redact(record, [key for key in keys if key])
        self.traces_log.parent.mkdir(parents=True, exist_ok=True)
        with self.traces_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
