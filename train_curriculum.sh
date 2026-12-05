#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
CURRICULUM_DIR="$ROOT_DIR/curriculum"
EPOCHS="${TRAIN_EPOCHS:-40}"
DEVICE="${TRAIN_DEVICE:-auto}"
if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  python_command=("$ROOT_DIR/.venv/bin/python")
else
  python_command=(uv run --no-sync python)
fi
english_files=(
  "$ROOT_DIR/tests/examples/english_basic.txt"
  "$ROOT_DIR/tests/examples/english_relations.txt"
)
cpp_files=()
unsupported_files=()

while IFS= read -r -d '' file; do
  case "$file" in
    *.txt)
      english_files+=("$file")
      ;;
    *.cpp|*.c)
      cpp_files+=("$file")
      ;;
    *)
      unsupported_files+=("$file")
      ;;
  esac
done < <(find "$CURRICULUM_DIR" -type f -print0 | sort -z)

if ((${#unsupported_files[@]} > 0)); then
  echo "Skipping ${#unsupported_files[@]} files without a matching starter grammar:" >&2
  printf '  %s\n' "${unsupported_files[@]}" >&2
fi

echo "Checking English grammar compatibility in the starter examples and curriculum .txt files"
english_count=$("${python_command[@]}" "$ROOT_DIR/train.py" \
  --grammar "$ROOT_DIR/grammars/simple_english.bnf" \
  --data "${english_files[@]}" \
  --skip-unparseable \
  --check-data)
trained_models=0
if ((english_count >= 2)); then
  echo "Training the English model from $english_count parseable documents"
  "${python_command[@]}" "$ROOT_DIR/train.py" \
    --grammar "$ROOT_DIR/grammars/simple_english.bnf" \
    --data "${english_files[@]}" \
    --skip-unparseable \
    --epochs "$EPOCHS" \
    --device "$DEVICE" \
    --output "$ROOT_DIR/checkpoints/curriculum-english.pt"
  trained_models=$((trained_models + 1))
else
  echo "Skipping English training: only $english_count documents match the grammar"
fi

cpp_count=0
if ((${#cpp_files[@]} > 0)); then
  echo "Checking C++ subset compatibility in curriculum .cpp/.c files"
  cpp_count=$("${python_command[@]}" "$ROOT_DIR/train.py" \
    --grammar "$ROOT_DIR/grammars/cpp_subset.bnf" \
    --data "${cpp_files[@]}" \
    --skip-unparseable \
    --check-data)
fi
if ((cpp_count >= 2)); then
  echo "Training the C++ subset model from $cpp_count parseable documents"
  "${python_command[@]}" "$ROOT_DIR/train.py" \
    --grammar "$ROOT_DIR/grammars/cpp_subset.bnf" \
    --data "${cpp_files[@]}" \
    --skip-unparseable \
    --epochs "$EPOCHS" \
    --device "$DEVICE" \
    --output "$ROOT_DIR/checkpoints/curriculum-cpp.pt"
  trained_models=$((trained_models + 1))
else
  echo "Skipping C++ training: only $cpp_count documents match the grammar"
fi

if ((trained_models == 0)); then
  echo "No curriculum model was trained; fewer than two documents matched either grammar" >&2
  exit 1
fi
