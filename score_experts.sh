#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
status=0

usage() {
  printf 'usage: %s [--latest] [--expert <name>]\n' "$(basename "$0")"
  printf '\nScore the focused expert checkpoints in checkpoints/.\n'
  printf '\n  --expert NAME  Score only one expert: math, agents, logic, or coding.\n'
  printf '\n  --latest   Score the newest training snapshot (focused-<expert>.pt.resume-<timestamp>.pt)\n'
  printf '             instead of the best-validation checkpoint (focused-<expert>.pt).\n'
  printf '  -h, --help Show this message.\n'
}

latest=0
selected_expert=""
while (( $# > 0 )); do
  case "$1" in
    --latest) latest=1 ;;
    --expert)
      if (( $# < 2 )) || [[ "$2" == -* ]]; then
        printf '%s\n' '--expert requires a name' >&2
        usage >&2
        exit 2
      fi
      selected_expert="$2"
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ -n "$selected_expert" ]]; then
  case "$selected_expert" in
    math|agents|logic|coding) ;;
    *)
      printf 'unknown expert: %s (choose math, agents, logic, or coding)\n' "$selected_expert" >&2
      exit 2
      ;;
  esac
fi

selected() {
  [[ -z "$selected_expert" || "$selected_expert" == "$1" ]]
}

# Resume snapshots carry a fixed-width UTC timestamp, so the last glob match is
# the newest one, matching the resume selection in train.py.
latest_snapshot() {
  local expert="$1"
  shopt -s nullglob
  local snapshots=(
    "checkpoints/focused-$expert.pt.resume-"[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]T[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]Z.pt
  )
  shopt -u nullglob
  (( ${#snapshots[@]} > 0 )) || return 1
  printf '%s\n' "${snapshots[-1]}"
}

# score_expert EXPERT SUITE [score.sh options]: EXPERT selects the checkpoint,
# SUITE names the report and trace files so multiple suites sharing one
# expert checkpoint do not overwrite each other.
score_expert() {
  local expert="$1"
  local suite="$2"
  shift 2
  local checkpoint="checkpoints/focused-$expert.pt"
  if (( latest )); then
    if ! checkpoint="$(latest_snapshot "$expert")"; then
      printf 'Missing latest %s checkpoint: checkpoints/focused-%s.pt.resume-<timestamp>.pt\n' "$expert" "$expert" >&2
      status=1
      return
    fi
  fi
  if [[ ! -f "$checkpoint" ]]; then
    printf 'Missing %s checkpoint: %s\n' "$expert" "$checkpoint" >&2
    status=1
    return
  fi

  printf '\nScoring %s (%s)\n' "$suite" "$checkpoint"
  ./score.sh "$checkpoint" --tb=short -s -q \
    --junitxml="checkpoints/score-$suite.junit.xml" \
    --html="checkpoints/score-$suite.html" \
    --score-log="checkpoints/score-$suite.trace.jsonl" "$@" || status=1
}

# The math checkpoint contains both mathematics and physics, scored as two
# suites so their reports and traces do not overwrite each other.
if selected math; then
  score_expert math math-questions -k test_checkpoint_answer --questions tests/score_questions.jsonl --count 14
  score_expert math math-physics -k test_checkpoint_answer --questions tests/score_physics.jsonl --count 6
fi
if selected agents; then
  score_expert agents agents -k test_checkpoint_tool_call
fi
if selected logic; then
  score_expert logic logic -k test_checkpoint_answer --questions tests/score_logic.jsonl --count 7
fi
if selected coding; then
  score_expert coding coding -k "test_checkpoint_answer or test_checkpoint_stack_trace_fix or test_checkpoint_long_generation" --questions tests/score_coding.jsonl --count 11
fi
exit "$status"
