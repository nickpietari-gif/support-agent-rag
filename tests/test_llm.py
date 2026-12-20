"""Tests for the LLM wrappers; the Gemini client is mocked."""

from unittest.mock import MagicMock

import pytest
from google.genai import types

from support_agent.llm import (
    FakeLLM,
    GeminiLLM,
    LLMResponse,
    Message,
    ToolCall,
    ToolResult,
    ToolSpec,
)

SPEC = ToolSpec("search_kb", "Search.", {"type": "object", "properties": {}})


def _reply(*parts: types.Part) -> types.GenerateContentResponse:
    content = types.Content(role="model", parts=list(parts))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def test_gemini_sends_history_and_reads_tool_calls() -> None:
    client = MagicMock()
    call = types.FunctionCall(id="2", name="search_kb", args={"query": "cables"})
    client.models.generate_content.return_value = _reply(
        types.Part(text="hidden", thought=True),
        types.Part(text="Looking."),
        types.Part(function_call=call, thought_signature=b"sig"),
    )
    history = [
        Message("user", text="Hi"),
        Message("model", tool_calls=(ToolCall("search_kb", {}, "1"),)),
        Message("tool", tool_results=(ToolResult("search_kb", {"chunks": []}, "1"),)),
    ]

    response = GeminiLLM("key", "model-x", client=client).generate("sys", history, [SPEC])

    assert response.text == "Looking."
    assert response.tool_calls == (ToolCall("search_kb", {"query": "cables"}, "2"),)
    sent = client.models.generate_content.call_args.kwargs
    assert sent["model"] == "model-x"
    assert [content.role for content in sent["contents"]] == ["user", "model", "user"]
    assert sent["contents"][2].parts[0].function_response.id == "1"
    assert sent["config"].system_instruction == "sys"
    assert sent["config"].tools[0].function_declarations[0].name == "search_kb"


def test_gemini_returns_raw_turn_unchanged() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _reply(types.Part(text="ok"))
    raw = types.Content(role="model", parts=[types.Part(text="x", thought_signature=b"sig")])

    GeminiLLM("key", "m", client=client).generate("sys", [Message("model", raw=raw)], [])

    sent = client.models.generate_content.call_args.kwargs
    assert sent["contents"] == [raw]
    assert sent["config"].tools is None


def test_gemini_blocked_reply_is_empty() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = types.GenerateContentResponse()

    response = GeminiLLM("key", "m", client=client).generate("sys", [], [])

    assert response == LLMResponse()


def test_fake_llm_replays_script_then_fails() -> None:
    llm = FakeLLM([LLMResponse(text="one")])
    history = [Message("user", text="Hi")]

    assert llm.generate("sys", history, []).text == "one"
    history.append(Message("model", text="one"))
    assert len(llm.calls[0][1]) == 1
    with pytest.raises(RuntimeError):
        llm.generate("sys", history, [])
