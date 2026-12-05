#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
EPOCHS="${TRAIN_EPOCHS:-40}"
DEVICE="${TRAIN_DEVICE:-auto}"
PARSE_WORKERS="${TRAIN_PARSE_WORKERS:-4}"
if [[ -x .venv/bin/python ]]; then
  python_command=(.venv/bin/python)
else
  python_command=(uv run --no-sync python)
fi

grammars=(grammars/*.bnf)
data=(tests/examples/english_basic.txt tests/examples/english_relations.txt tests/examples/ambiguous_expression.txt)
unsupported_files=()
while IFS= read -r -d '' file; do
  case "$file" in
    *.txt|*.cpp|*.c) data+=("$file") ;;
    *) unsupported_files+=("$file") ;;
  esac
done < <(find curriculum -type f -print0 | sort -z)

omitted_log=checkpoints/curriculum-omitted.log
mkdir -p checkpoints
: > "$omitted_log"
echo "Writing omitted files and samples to $omitted_log" >&2

if ((${#unsupported_files[@]} > 0)); then
  echo "Skipping ${#unsupported_files[@]} files outside the curriculum's supported extensions:" >&2
  printf '  %s\n' "${unsupported_files[@]}" >&2
  printf 'unsupported extension: %s\n' "${unsupported_files[@]}" >> "$omitted_log"
fi

echo "Training one curriculum model with ${#grammars[@]} grammars" >&2
exec "${python_command[@]}" -u train.py \
  --grammar "${grammars[@]}" \
  --data "${data[@]}" \
  --skip-unparseable \
  --omitted-log "$omitted_log" \
  --epochs "$EPOCHS" \
  --device "$DEVICE" \
  --parse-workers "$PARSE_WORKERS" \
  --output checkpoints/curriculum.pt
