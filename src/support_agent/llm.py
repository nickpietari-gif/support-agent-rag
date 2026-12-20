"""Talk to a language model that can ask for tool calls."""

from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import types


@dataclass(frozen=True)
class ToolSpec:
    """A tool offered to the model; `parameters` is a JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """The model's request to run a tool."""

    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class ToolResult:
    """The output of one tool call, sent back to the model."""

    name: str
    result: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """One model turn: text, tool calls, or both.

    `raw` is the provider's own form of the turn. It must go back with the history,
    because Gemini attaches thought signatures to its function calls.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    raw: Any = None


@dataclass(frozen=True)
class Message:
    """One entry of the conversation history."""

    role: str  # "user", "model" or "tool"
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    raw: Any = None


class LLM(Protocol):
    """Anything that can produce the next model turn."""

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """Return the model's reply to the conversation."""
        ...


def _to_content(message: Message) -> types.Content:
    """Convert a history entry to Gemini's format."""
    if message.raw is not None:
        return message.raw
    parts = [types.Part(text=message.text)] if message.text else []
    parts += [
        types.Part(function_call=types.FunctionCall(id=call.id, name=call.name, args=call.args))
        for call in message.tool_calls
    ]
    parts += [
        types.Part(
            function_response=types.FunctionResponse(
                id=item.id, name=item.name, response=item.result
            )
        )
        for item in message.tool_results
    ]
    # Gemini has no "tool" role: function responses are sent as the user.
    role = "model" if message.role == "model" else "user"
    return types.Content(role=role, parts=parts)


def _to_config(system: str, tools: list[ToolSpec]) -> types.GenerateContentConfig:
    """Build the request config with the system prompt and tool declarations."""
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.parameters,
        )
        for tool in tools
    ]
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=declarations)] if declarations else None,
    )


def _to_response(response: types.GenerateContentResponse) -> LLMResponse:
    """Read text and tool calls from Gemini's reply; a blocked reply is empty."""
    content = response.candidates[0].content if response.candidates else None
    if content is None or not content.parts:
        return LLMResponse()
    text = "".join(part.text for part in content.parts if part.text and not part.thought)
    calls = tuple(
        ToolCall(part.function_call.name, part.function_call.args or {}, part.function_call.id)
        for part in content.parts
        if part.function_call
    )
    return LLMResponse(text=text, tool_calls=calls, raw=content)


class GeminiLLM:
    """Gemini through google-genai, with manual function calling."""

    def __init__(self, api_key: str, model: str, client: genai.Client | None = None) -> None:
        """Create the client; `client` can be injected for tests."""
        self._client = client or genai.Client(api_key=api_key)
        self._model = model

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """Send the conversation to Gemini and return its reply."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=[_to_content(message) for message in messages],
            config=_to_config(system, tools),
        )
        return _to_response(response)


class FakeLLM:
    """Replay scripted responses and record what was asked, for tests."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        """Set the script."""
        self._responses = list(responses)
        self.calls: list[tuple[str, list[Message], list[ToolSpec]]] = []

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """Return the next scripted response."""
        self.calls.append((system, list(messages), list(tools)))
        if not self._responses:
            raise RuntimeError("FakeLLM has no more scripted responses")
        return self._responses.pop(0)
