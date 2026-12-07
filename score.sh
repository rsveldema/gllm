#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python score.py "$@"
fi
exec uv run --no-sync python score.py "$@"
