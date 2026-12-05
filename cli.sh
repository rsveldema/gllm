#!/usr/bin/env bash
set -euo pipefail

if (($# > 0)); then
  echo "Usage: $0" >&2
  exit 2
fi

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python cli.py checkpoints/english-demo.pt
fi
exec uv run --no-sync python cli.py checkpoints/english-demo.pt
