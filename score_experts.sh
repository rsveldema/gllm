#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
status=0

score_expert() {
  local expert="$1" checkpoint="checkpoints/focused-$1.pt"
  shift
  if [[ ! -f "$checkpoint" ]]; then
    printf 'Missing %s checkpoint: %s\n' "$expert" "$checkpoint" >&2
    status=1
    return
  fi

  printf '\nScoring %s (%s)\n' "$expert" "$checkpoint"
  ./score.sh "$checkpoint" --tb=short --show-capture=no -q \
    --junitxml="checkpoints/score-$expert.junit.xml" \
    --score-log="checkpoints/score-$expert.trace.jsonl" "$@" || status=1
}

score_expert math -k test_checkpoint_answer --questions tests/score_questions.jsonl
score_expert tools -k test_checkpoint_tool_call
score_expert logic -k test_checkpoint_answer --questions tests/score_logic.jsonl --count 5
score_expert coding -k test_checkpoint_answer --questions tests/score_coding.jsonl --count 5
score_expert physics -k test_checkpoint_answer --questions tests/score_physics.jsonl --count 5
exit "$status"
