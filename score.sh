#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python -m pytest tests/score_checkpoint.py --junitxml=checkpoints/score.junit.xml "$@"
fi
exec uv run --no-sync python -m pytest tests/score_checkpoint.py --junitxml=checkpoints/score.junit.xml "$@"
