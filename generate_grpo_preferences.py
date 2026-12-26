"""Generate offline GRPO answer groups from one trained expert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gllm import ParseError
from gllm.text_answer_graph import _validate_answer
from cli import NextWordPredictor, ToolPolicy
from grpo_rewards import REWARD_STRATEGIES, answer_reward
from train import (
    EpochGenerator,
    _generated_example_groups,
    _parse_qa_record,
    _qa_example_groups,
    _qa_jsonl_record,
)


def _loadable(context, question: str, answer: str, output_type: str) -> bool:
    """Mirror train._preference_groups validation so written groups always load."""
    try:
        fields = _parse_qa_record(_qa_jsonl_record(
            context, question, answer, output_type=output_type,
        ))
        _validate_answer(
            fields["question"], fields["answer"],
            code_hint="code" if fields["output_type"] == "code" else None,
        )
    except (ParseError, TypeError, ValueError):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=512)
    parser.add_argument(
        "--reward-strategy",
        choices=REWARD_STRATEGIES,
        default="prefer_correct_and_shortest_answer",
    )
    args = parser.parse_args()
    if args.groups <= 0:
        parser.error("--groups must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    predictor = NextWordPredictor(args.checkpoint)
    generated_by_family = []
    for raw in config.get("epoch_generators", []):
        generator = EpochGenerator(
            raw["name"], raw["priority"], raw["grammar"], raw["variants"],
        )
        records = [
            group[0] for group in _generated_example_groups(generator, 1, 42)
        ]
        sample_count = min(len(records), 32)
        selected_indices = {
            round(index * (len(records) - 1) / max(sample_count - 1, 1))
            for index in range(sample_count)
        }
        generated_by_family.append([
            *[records[index] for index in sorted(selected_indices)],
            *[record for index, record in enumerate(records) if index not in selected_indices],
        ])
    examples = []
    for index in range(max(map(len, generated_by_family), default=0)):
        examples.extend(
            family[index] for family in generated_by_family if index < len(family)
        )
    paths = [
        Path(source["path"])
        for source in config["data"]
        if source["split"] != "validation" and Path(source["path"]).is_file()
    ]
    examples.extend(group[0] for group in _qa_example_groups(paths))
    rows = []
    for example in examples:
        if len(rows) >= args.groups:
            break
        try:
            alternatives = predictor.alternatives(
                example.question, history=example.context,
                policy=ToolPolicy(execute=False), output_type=example.output_type,
                max_generated_tokens=min(predictor.max_generated_tokens, 512),
                num_alternatives=predictor.num_alternatives,
                beam_width=predictor.beam_width,
            )
        except ValueError:
            continue
        answers = [
            answer
            for answer in dict.fromkeys([example.answer, *alternatives])
            if _loadable(
                example.context, example.question, answer, example.output_type,
            )
        ]
        if len(answers) < 2:
            continue
        candidates = [
            {
                "answer": answer,
                "reward": answer_reward(
                    example.question, answer, example.answer, example.output_type,
                    strategy=args.reward_strategy,
                ),
            }
            for answer in answers
        ]
        if len({candidate["reward"] for candidate in candidates}) < 2:
            continue
        rows.append({
            "context": example.context,
            "question": example.question,
            "output_type": example.output_type,
            "candidates": candidates,
        })
    if not rows:
        raise RuntimeError("no reward-varying GRPO groups were generated")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} GRPO groups to {args.output}")


if __name__ == "__main__":
    main()
