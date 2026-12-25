#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
shopt -s nullglob
checkpoints=(checkpoints/*.pt)

if (( ${#checkpoints[@]} == 0 )); then
  printf 'No checkpoints found in checkpoints/\n' >&2
  exit 1
fi

if [[ -x .venv/bin/python ]]; then
  exec .venv/bin/python -u validate_checkpoint.py "${checkpoints[@]}"
fi

exec uv run --no-sync python -u validate_checkpoint.py "${checkpoints[@]}"
