#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
exec uv run --no-sync python train.py \
  --grammar grammars/simple_english.bnf \
  --data tests/examples/english_basic.txt tests/examples/english_relations.txt \
  --output checkpoints/english-demo.pt
