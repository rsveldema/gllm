#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

usage() {
  printf 'usage: %s [--latest] [--cpu] [--jobs N] [--threads N] [--max-generated-tokens N] [checkpoint] [pytest options...]\n' "$(basename "$0")"
  printf '\nScore one checkpoint with every scoring test in tests/score_checkpoint.py in a\n'
  printf 'single pytest run, producing one passed/failed/deselected summary and one report.\n'
  printf '\n  --latest     Score the newest resume snapshot (checkpoints/<name>.pt.resume-<timestamp>.pt)\n'
  printf '               instead of a finished checkpoint. With no checkpoint argument, the newest\n'
  printf '               snapshot across all training runs in checkpoints/ is used.\n'
  printf '  --cpu        Force PyTorch onto the CPU by emptying CUDA_VISIBLE_DEVICES, so device\n'
  printf '               auto-selection cannot pick a GPU (honored by CUDA and ROCm).\n'
  printf '  --jobs N     Run scoring with N parallel xdist workers (pytest -n N). Each worker\n'
  printf '               loads its own model copy, so RAM use scales with N. Trace parts merge\n'
  printf '               into the usual report files.\n'
  printf '  --threads N  PyTorch CPU threads per scoring process (default: 1). Multiplies with\n'
  printf '               --jobs: N workers with M threads each.\n'
  printf '  --max-generated-tokens N\n'
  printf '               Cap generated tokens per answer (default: checkpoint value, 8192).\n'
  printf '               Tests with their own explicit limit (long generation) are unaffected.\n'
  printf '  checkpoint   Checkpoint to score (default: checkpoints/curriculum.pt).\n'
  printf '  -h, --help   Show this message.\n'
  printf '\nOptions must come before the checkpoint; remaining arguments pass through to pytest.\n'
  printf 'Reports: checkpoints/score-all.junit.xml, checkpoints/score-all.html (self-contained),\n'
  printf 'and checkpoints/score-all.trace.jsonl.\n'
}

latest=0
cpu=0
jobs=0
threads=0
max_tokens=0
checkpoint=""
while (( $# > 0 )); do
  case "$1" in
    --latest) latest=1 ;;
    --cpu) cpu=1 ;;
    --jobs)
      if (( $# < 2 )) || [[ "$2" == -* ]] || [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' '--jobs requires a positive integer' >&2
        usage >&2
        exit 2
      fi
      jobs="$2"
      shift
      ;;
    --threads)
      if (( $# < 2 )) || [[ "$2" == -* ]] || [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' '--threads requires a positive integer' >&2
        usage >&2
        exit 2
      fi
      threads="$2"
      shift
      ;;
    --max-generated-tokens)
      if (( $# < 2 )) || [[ "$2" == -* ]] || [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' '--max-generated-tokens requires a positive integer' >&2
        usage >&2
        exit 2
      fi
      max_tokens="$2"
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    -*) break ;;
    *) checkpoint="$1"; shift; break ;;
  esac
  shift
done
pytest_args=("$@")
if (( jobs > 0 )); then
  pytest_args=(-n "$jobs" "${pytest_args[@]}")
fi
if (( threads > 0 )); then
  pytest_args=(--threads "$threads" "${pytest_args[@]}")
fi
if (( max_tokens > 0 )); then
  pytest_args=(--max-generated-tokens "$max_tokens" "${pytest_args[@]}")
fi

if (( cpu )); then
  # Hide every GPU from PyTorch (CUDA and ROCm both honor this variable), so
  # the scoring fixtures' device "auto" selection falls back to the CPU.
  export CUDA_VISIBLE_DEVICES=""
fi

# Compare fixed-width UTC timestamps independently of model names.
latest_snapshot() {
  local base="$1"
  local LC_ALL=C
  shopt -s nullglob
  local snapshots=()
  if [[ -n "$base" ]]; then
    snapshots=( "${base}.resume-"[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]Z.pt )
  else
    snapshots=( checkpoints/*.pt.resume-[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]Z.pt )
  fi
  shopt -u nullglob
  local newest="" newest_timestamp="" snapshot timestamp
  for snapshot in "${snapshots[@]}"; do
    [[ -f "$snapshot" ]] || continue
    timestamp="${snapshot##*.resume-}"
    if [[ -z "$newest" || "$timestamp" > "$newest_timestamp" ]]; then
      newest="$snapshot"
      newest_timestamp="$timestamp"
    fi
  done
  [[ -n "$newest" ]] || return 1
  printf '%s\n' "$newest"
}

if (( latest )); then
  resolved=""
  if ! resolved="$(latest_snapshot "$checkpoint")"; then
    printf 'No resume snapshot found for %s (pass a checkpoint without --latest, or train first)\n' \
      "${checkpoint:-checkpoints/}" >&2
    exit 1
  fi
  checkpoint="$resolved"
else
  checkpoint="${checkpoint:-checkpoints/curriculum.pt}"
fi
if [[ ! -f "$checkpoint" ]]; then
  printf 'Missing checkpoint: %s\n' "$checkpoint" >&2
  exit 1
fi

# A single pytest run accepts one --questions file, so concatenate every answer
# suite into a temporary JSONL; each record carries its own expected answer and
# the parametrized test ids stay unique via their index. World history keeps
# score.sh's default of 10 questions. The remaining tests (tool calls, stack
# trace, long generation, multiple answers) load their own inputs and join the
# same run without a -k filter.
questions_file="$(mktemp)"
trap 'rm -f "$questions_file"' EXIT
head -n 10 curriculum_qa/world_history.jsonl > "$questions_file"
cat tests/score_questions.jsonl \
    tests/score_physics.jsonl \
    tests/score_logic.jsonl \
    tests/score_logic_one_hop.jsonl \
    tests/score_logic_reachability.jsonl \
    tests/score_logic_two_hop.jsonl \
    tests/score_logic_balanced.jsonl \
    tests/score_logic_fork.jsonl \
    tests/score_coding.jsonl >> "$questions_file"
total=$(wc -l < "$questions_file" | tr -d ' ')

printf 'Scoring %s: %d answer questions plus tool-call, stack-trace, and generation checks\n' \
  "$checkpoint" "$total"
./score.sh "$checkpoint" --tb=short -s -q \
  --questions "$questions_file" --count "$total" \
  --junitxml=checkpoints/score-all.junit.xml \
  --html=checkpoints/score-all.html \
  --score-log=checkpoints/score-all.trace.jsonl \
  "${pytest_args[@]}"
