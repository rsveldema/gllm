#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  python_command=(.venv/bin/python)
else
  python_command=(uv run --no-sync python)
fi
exec "${python_command[@]}" train.py --config configs/train-single-example.json
