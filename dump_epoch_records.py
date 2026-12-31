"""Dump one epoch's generated training records to JSONL for inspection.

Reproduces exactly what the trainer feeds into an epoch: every configured
epoch generator is sampled through train._generated_example_groups — the same
seed formula, record validation, and generated:<name>:<epoch>:<index> source
labels the training loop uses — and each CompletionExample is written as one
JSON line. The static curriculum_qa/*.jsonl records already live on disk, so
this dumps only the per-epoch generated part of the training set.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import train

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/train-all-in-one.json",
        help="training config providing epoch_generators "
             "(default: configs/train-all-in-one.json)",
    )
    parser.add_argument(
        "--epoch", type=int, required=True,
        help="1-based epoch number, matching the trainer's epoch loop",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="training seed (default: 42, matching train.py --seed)",
    )
    parser.add_argument(
        "--generator", default=None,
        help="restrict the dump to one generator name (default: all)",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSONL file to write")
    args = parser.parse_args()
    if args.epoch < 1:
        parser.error("--epoch must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    generators = [
        train.EpochGenerator(
            source["name"], source["priority"], source["grammar"], source["variants"],
        )
        for source in config.get("epoch_generators", [])
    ]
    unknown = [
        generator.name for generator in generators
        if generator.name not in train.EPOCH_GENERATORS
    ]
    if unknown:
        parser.error(f"{args.config}: unknown epoch generators: {unknown}")
    if args.generator is not None:
        generators = [generator for generator in generators if generator.name == args.generator]
        if not generators:
            parser.error(f"no generator named {args.generator!r} in {args.config}")

    cache: dict = {}
    count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for generator in generators:
            for group in train._generated_example_groups(
                generator, args.epoch, args.seed, cache,
            ):
                for example in group:
                    stream.write(
                        json.dumps(asdict(example), ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    )
                    count += 1
    print(
        f"wrote {count} records from {len(generators)} generator(s) "
        f"for epoch {args.epoch} to {args.output}"
    )


if __name__ == "__main__":
    main()
