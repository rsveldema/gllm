#!/usr/bin/env bash
set -euo pipefail

if (($# > 0)); then
  echo "Usage: $0" >&2
  exit 2
fi

cd "$(dirname "$0")"
checkpoint=checkpoints/curriculum.pt
if [[ ! -f "$checkpoint" ]]; then
  echo "Run ./train_curriculum.sh to create $checkpoint." >&2
  exit 1
fi

if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python cli.py "$checkpoint"
fi
exec uv run --no-sync python cli.py "$checkpoint"
