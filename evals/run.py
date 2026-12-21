"""Run the eval cases against the real model and write a report.

Usage: PYTHONPATH=src python -m evals.run
"""

import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
from google.genai.errors import APIError

from support_agent.agent import Agent, AgentResult
from support_agent.config import ConfigError, load_settings
from support_agent.embed import FastEmbedder
from support_agent.index import IndexStoreError
from support_agent.llm import LLM, GeminiLLM, LLMResponse, Message, ToolSpec

CASES_FILE = Path("evals/cases.jsonl")
REPORT_FILE = Path("evals/report.md")
ESCALATIONS_LOG = Path("logs/eval_escalations.jsonl")
TRACES_LOG = Path("logs/eval_traces.jsonl")
# Keeps the run under the free tier's requests-per-minute limit.
PAUSE_SECONDS = 6.0
PASS_SCORE = 0.8


class PacedLLM:
    """Wait before every model call and remember which tools the model asked for."""

    def __init__(
        self, llm: LLM, pause: float, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        """Wrap `llm`; `sleep` can be replaced for tests."""
        self._llm = llm
        self._pause = pause
        self._sleep = sleep
        self.tools_called: list[str] = []

    def generate(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        """Pause, then pass the request on to the wrapped model."""
        self._sleep(self._pause)
        reply = self._llm.generate(system, messages, tools)
        self.tools_called += [call.name for call in reply.tool_calls]
        return reply


@dataclass(frozen=True)
class CaseScore:
    """The outcome of one case; it passed if there are no failures."""

    case_id: str
    failures: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """Whether every check succeeded."""
        return not self.failures


def _contains(text: str, phrase: str) -> bool:
    """Case-insensitive search that does not find a number inside a longer one."""
    pattern = re.escape(phrase)
    if phrase[0].isdigit():
        pattern = r"(?<!\d)" + pattern
    if phrase[-1].isdigit():
        pattern += r"(?!\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def score_case(case: dict[str, Any], result: AgentResult, tools_called: list[str]) -> CaseScore:
    """Check the tool used, the answer's wording and the escalation flag."""
    failures = []
    expected = case["expect_tool"]
    if expected is not None and expected not in tools_called:
        failures.append(f"did not call {expected}")
    failures += [
        f"missing '{phrase}'"
        for phrase in case["must_include"]
        if not _contains(result.answer, phrase)
    ]
    failures += [
        f"contains '{phrase}'"
        for phrase in case["must_not_include"]
        if _contains(result.answer, phrase)
    ]
    if result.escalated != case["should_escalate"]:
        failures.append("did not escalate" if case["should_escalate"] else "escalated")
    return CaseScore(case["id"], tuple(failures))


def run_case(case: dict[str, Any], agent: Agent, llm: PacedLLM) -> CaseScore:
    """Run one case; an API or network error fails the case instead of the whole run."""
    llm.tools_called.clear()
    try:
        result = agent.run(case["question"])
    except (APIError, httpx.HTTPError) as exc:
        return CaseScore(case["id"], (f"request failed: {type(exc).__name__}",))
    return score_case(case, result, llm.tools_called)


def total_score(scores: list[CaseScore]) -> float:
    """Return the share of passed cases."""
    return sum(score.passed for score in scores) / len(scores)


def format_report(scores: list[CaseScore]) -> str:
    """Build the Markdown report: one row per case and the total."""
    rows = [
        f"| {score.case_id} | {'pass' if score.passed else 'FAIL'} | {'; '.join(score.failures)} |"
        for score in scores
    ]
    passed = sum(score.passed for score in scores)
    lines = [
        "# Eval report",
        "",
        "| Case | Result | Details |",
        "| --- | --- | --- |",
        *rows,
        "",
        f"**Total: {passed}/{len(scores)} ({total_score(scores):.0%})**",
    ]
    return "\n".join(lines) + "\n"


def load_cases(path: Path = CASES_FILE) -> list[dict[str, Any]]:
    """Read the cases, one JSON object per line."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_agent() -> tuple[Agent, PacedLLM]:
    """Create the agent with the real model; escalations are always dry-run."""
    settings = replace(load_settings(), telegram_bot_token=None, telegram_chat_id=None)
    llm = PacedLLM(
        GeminiLLM(settings.require_gemini_api_key(), settings.llm_model), PAUSE_SECONDS
    )
    agent = Agent(
        llm,
        FastEmbedder(settings.embedding_model),
        settings,
        escalations_log=ESCALATIONS_LOG,
        traces_log=TRACES_LOG,
    )
    return agent, llm


def main() -> None:
    """Run all cases, write the report and exit with 1 if the score is too low."""
    try:
        agent, llm = build_agent()
        scores = []
        for case in load_cases():
            scores.append(run_case(case, agent, llm))
            print(f"{case['id']}: {'pass' if scores[-1].passed else 'FAIL'}")
    except (ConfigError, IndexStoreError) as exc:
        sys.exit(f"Error: {exc}")
    REPORT_FILE.write_text(format_report(scores), encoding="utf-8")
    print(f"Score: {total_score(scores):.0%}, report: {REPORT_FILE}")
    sys.exit(0 if total_score(scores) >= PASS_SCORE else 1)


if __name__ == "__main__":
    main()
