#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  python_command=(.venv/bin/python)
else
  python_command=(uv run --no-sync python)
fi
exec "${python_command[@]}" train.py \
  --grammar grammars/simple_english.bnf \
  --data tests/examples/english_basic.txt tests/examples/english_relations.txt \
  --output checkpoints/english-demo.pt
