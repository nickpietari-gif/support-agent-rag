#!/bin/bash
# Runs SPEC.md checkboxes one by one, each in a clean Claude Code context.
# Usage: ./factory.sh            (4 checkboxes, no push)
#        MAX_TASKS=2 ./factory.sh
#        PUSH=1 ./factory.sh     (push the branch at the end)
set -e

MAX_TASKS="${MAX_TASKS:-4}"
PUSH="${PUSH:-0}"
mkdir -p logs

CURRENT_BRANCH=$(git branch --show-current)
if [ "$CURRENT_BRANCH" = "main" ] || [ "$CURRENT_BRANCH" = "master" ]; then
  echo "Error: switch to a feature branch first (for example: git checkout -b feat/kb)"
  exit 1
fi

if [ -n "$(git status --porcelain -- . ':!logs')" ]; then
  echo "Error: you have uncommitted changes. Commit or stash them first (git status)."
  exit 1
fi

for ((i=1; i<=MAX_TASKS; i++)); do
  if [ -f "BLOCKERS.md" ]; then
    echo "STOP: BLOCKERS.md found. Check the problem by hand."
    exit 1
  fi

  if ! grep -q -- "- \[ \]" SPEC.md; then
    echo "All SPEC.md items are done!"
    break
  fi

  NEXT=$(grep -m1 -- "- \[ \]" SPEC.md)
  echo "=== Branch: $CURRENT_BRANCH | Run $i/$MAX_TASKS ==="
  echo "Task: $NEXT"

  claude -p --model sonnet --max-turns 40 \
    --allowedTools "Read,Write,Edit,Grep,Glob,Agent,Bash(git status),Bash(git diff *),Bash(git add *),Bash(git commit *),Bash(PYTHONPATH=src .venv/bin/pytest *),Bash(.venv/bin/pytest *),Bash(PYTHONPATH=src .venv/bin/python -m *)" \
    -- "Read SPEC.md. Take ONLY THE FIRST unchecked item (- [ ]).
     1. Implement it, following CLAUDE.md.
     2. Call the reviewer subagent to check the diff and run the targeted test.
     3. If the reviewer returns REJECTED you have AT MOST 2 attempts to fix the code.
     4. On APPROVED: mark the item [x] in SPEC.md and make one git commit.
     5. If tests still fail after 2 attempts: do NOT commit, write the problem and the error text to BLOCKERS.md and finish." \
    2>&1 | tee "logs/run-$(date +%Y%m%d-%H%M%S)-$i.log"

  sleep 3
done

if [ -f "BLOCKERS.md" ]; then
  echo "Stopped because of a failing test. Details in BLOCKERS.md."
  exit 1
fi

echo "Done. Review the work now: git log --oneline -n $MAX_TASKS ; git log -p -n $MAX_TASKS"
if [ "$PUSH" = "1" ]; then
  git push -u origin "$CURRENT_BRANCH"
  echo "Branch pushed. Open a Pull Request on github.com."
else
  echo "Not pushed (PUSH=0). After review: git push -u origin $CURRENT_BRANCH"
fi
