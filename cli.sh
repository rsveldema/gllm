#!/usr/bin/env bash
set -euo pipefail

if (($# > 1)); then
  echo "Usage: $0 [checkpoint]" >&2
  exit 2
fi

cd "$(dirname "$0")"
checkpoint="${1:-checkpoints/curriculum.pt}"
if [[ ! -f "$checkpoint" ]]; then
  echo "Checkpoint not found: $checkpoint" >&2
  exit 1
fi

if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python cli.py "$checkpoint"
fi
exec uv run --no-sync python cli.py "$checkpoint"
