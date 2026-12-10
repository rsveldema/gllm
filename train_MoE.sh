#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -eq 0 ]]; then
  set -- "$project_dir/configs/focused-learning.example.json"
fi

if [[ -x "$project_dir/.venv/bin/python" ]]; then
  exec "$project_dir/.venv/bin/python" -u "$project_dir/focused_learning.py" "$@"
fi

exec uv run --project "$project_dir" --no-sync python -u "$project_dir/focused_learning.py" "$@"
