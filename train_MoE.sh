#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"

usage() {
  printf 'usage: %s [manifest] [focused_learning.py options]\n' "$(basename "$0")"
  printf '\nTrain the ordered shared-base curriculum, fine-tune each expert, then merge them.\n'
  printf '\n  --expert NAME   Train only this expert and skip the merge. NAME is the manifest\n'
  printf '                    topic name or its checkpoint name, so "math" and\n'
  printf '                    "focused-math.pt" both select the math expert. The existing\n'
  printf '                    base checkpoint is reused, never retrained.\n'
  printf '  --grpo, --gpro  After --expert training, generate Bubblewrap-scored answer\n'
  printf '                    groups and post-train checkpoints/focused-<expert>-grpo.pt.\n'
  printf '  --skip-training  Merge the existing expert checkpoints without training.\n'
  printf '  --resume         Resume stages with training snapshots, reuse completed stages,\n'
  printf '                    and continue with stages that have not started.\n'
  printf '  -h, --help       Show this message.\n'
  printf '\nThe manifest defaults to configs/focused-learning.example.json.\n'
}

for argument in "$@"; do
  case "$argument" in
    -h|--help) usage; exit 0 ;;
  esac
done

if [[ $# -eq 0 ]]; then
  set -- "$project_dir/configs/focused-learning-MoE.json"
fi

if [[ -x "$project_dir/.venv/bin/python" ]]; then
  exec "$project_dir/.venv/bin/python" -u "$project_dir/focused_learning.py" "$@"
fi

exec uv run --project "$project_dir" --no-sync python -u "$project_dir/focused_learning.py" "$@"
