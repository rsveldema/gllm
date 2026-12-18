#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
checkpoint_args=()
if (( $# > 0 )) && [[ "$1" != -* ]]; then
  checkpoint_args=(--checkpoint "$1")
  shift
fi

if [[ -x .venv/bin/python ]]; then
  python_command=(.venv/bin/python)
else
  python_command=(uv run --no-sync python)
fi
device_label="$("${python_command[@]}" -c 'import cli; print(cli.device_label())')"
printf 'Using device: %s\n' "$device_label"
exec "${python_command[@]}" -m pytest tests/score_checkpoint.py \
  --junitxml=checkpoints/score.junit.xml "${checkpoint_args[@]}" "$@"
