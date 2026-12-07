#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  python_command=(.venv/bin/python)
else
  python_command=(uv run --no-sync python)
fi

echo "Training one curriculum model with the configured grammars" >&2
exec "${python_command[@]}" -u train.py "$@"
