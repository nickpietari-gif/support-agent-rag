# Project rules
- Stack: Python 3.10+, venv in `.venv/`. Libraries: google-genai, fastembed, numpy, mcp, httpx, python-dotenv, pytest.
- Package code lives in `src/support_agent/`, tests in `tests/`. Run code as `python -m support_agent.<module>` with `PYTHONPATH=src`.
- Main spec: `SPEC.md`. Work strictly by checkboxes `- [ ]`, ONE checkbox per run, the first unchecked one.
- Secrets live only in `.env` (never read it, never print keys). Non-secret settings live in `config/config.json`.
- Tests must never call real APIs: use FakeLLM / FakeEmbedder / mocked httpx.
- Targeted test command: `PYTHONPATH=src .venv/bin/pytest tests/<file>.py -q 2>&1 | tail -n 15`. Do not run the whole suite.
- Do not read files longer than 500 lines whole: grep and read the needed range.
- Code style: small functions, type hints, docstrings in plain English, no unused code, no print-debugging left behind.
- Comments and docs in English (this is a public portfolio repo).

# Git process and fuse
- Work only on the current feature branch. Never switch to `main`.
- One atomic commit per finished checkbox (`feat:`, `fix:`, `test:`, `docs:`).
- Finish order: green test -> mark `[x]` in `SPEC.md` -> `git add` -> `git commit`.
- If tests still fail after 2 fix attempts: do NOT commit, write the diagnosis and the error text to `BLOCKERS.md` and stop.
