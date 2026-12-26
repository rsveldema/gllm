#!/usr/bin/env bash
# GRPO fine-tune of the all-in-one model with exact-answer rewards.
#
# Stage 1 samples alternative answers from the base checkpoint and scores them
# with grpo_rewards.answer_reward (correctness tiers first, then the configured
# length strategy within each tier). It needs the GPU, so run this script only
# when no other training is active.
#
# Stage 2 derives configs/train-all-in-one-grpo.json from
# configs/train-all-in-one.json (same data, same hyperparameters) and trains
# with the GRPO preference groups added on top of the normal SFT loss.
#
# Override via the environment:
#   BASE=checkpoints/all-in-one-candidate.pt.resume-XXX.pt GRPO_GROUPS=1024 ./continue-training-grpo.sh
#   REWARD_STRATEGY=prefer_correct_and_longest_answer ./continue-training-grpo.sh
set -euo pipefail
cd "$(dirname "$0")"

BASE="${BASE:-checkpoints/all-in-one2.pt}"
REWARD_STRATEGY="${REWARD_STRATEGY:-prefer_correct_and_shortest_answer}"
GROUPS_FILE="${GROUPS_FILE:-checkpoints/grpo-groups-all-in-one2-${REWARD_STRATEGY}.jsonl}"
CONFIG=configs/train-all-in-one-grpo.json
OUTPUT=checkpoints/all-in-one-grpo.pt

if [ ! -s "$GROUPS_FILE" ]; then
  .venv/bin/python generate_grpo_preferences.py \
    --checkpoint "$BASE" \
    --config configs/train-all-in-one.json \
    --output "$GROUPS_FILE" \
    --groups "${GRPO_GROUPS:-512}" \
    --reward-strategy "$REWARD_STRATEGY"
fi

BASE="$BASE" GROUPS_FILE="$GROUPS_FILE" OUTPUT="$OUTPUT" CONFIG="$CONFIG" .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

config = json.loads(Path("configs/train-all-in-one.json").read_text(encoding="utf-8"))
output = os.environ["OUTPUT"]
config.update({
    "base_checkpoint": os.environ["BASE"],
    "output": output,
    "omitted_log": output.replace(".pt", "-omitted.log"),
    "grpo_data": os.environ["GROUPS_FILE"],
})
Path(os.environ["CONFIG"]).write_text(
    json.dumps(config, indent=2) + "\n", encoding="utf-8",
)
print(f"wrote {os.environ['CONFIG']}")
PY

.venv/bin/python train.py --config "$CONFIG"
