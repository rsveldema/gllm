from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from merge_checkpoints import merge_checkpoints


ROOT = Path(__file__).resolve().parent


def _path(value: str, manifest_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest_dir / path).resolve()


def _expert_key(name: str) -> str:
    key = name.strip().lower().replace(" ", "-").replace("_", "-")
    return key.removesuffix(".pt")


def select_topic(topics: list[dict[str, Any]], requested: str) -> tuple[int, dict[str, Any]]:
    """Find one topic by its manifest name or its checkpoint name.

    "math" and "focused-math.pt" both name the math expert, so the launcher can
    use the same identifiers as score_experts.sh.
    """
    wanted = _expert_key(requested)
    matches = []
    for index, topic in enumerate(topics):
        names = {_expert_key(str(topic["name"]))}
        stem = _path(topic["output"], Path(".")).stem
        names.add(_expert_key(stem))
        names.add(_expert_key(stem.removeprefix("focused-")))
        if wanted in names:
            matches.append((index, topic))
    if not matches:
        available = ", ".join(str(topic["name"]) for topic in topics)
        raise ValueError(f"unknown expert {requested!r}; available experts: {available}")
    if len(matches) > 1:
        raise ValueError(f"expert {requested!r} is ambiguous in the manifest")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune topics independently from one base, then merge them with MergeKit."
    )
    parser.add_argument(
        "manifest", nargs="?", type=Path,
        default=ROOT / "configs/focused-learning.example.json",
        help="manifest of base, topics, and merge settings",
    )
    parser.add_argument("--skip-training", action="store_true", help="merge existing topic outputs")
    parser.add_argument(
        "--expert", metavar="NAME",
        help="train only this expert, reusing the existing base checkpoint and skipping the merge",
    )
    args = parser.parse_args()
    if args.expert and args.skip_training:
        parser.error("--expert cannot be combined with --skip-training")
    manifest_path = args.manifest.resolve()
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    base = _path(manifest["base_checkpoint"], manifest_dir)
    merged_output = _path(manifest["merged_output"], manifest_dir)
    topics = manifest.get("topics")
    minimum_topics = 1 if args.expert else 2
    if not isinstance(topics, list) or len(topics) < minimum_topics:
        raise ValueError(f"manifest topics must contain at least {minimum_topics} entries")

    config_dir = merged_output.parent / ".focused-configs"
    outputs = [_path(topic["output"], manifest_dir).resolve() for topic in topics]
    if not args.expert and len(set([base.resolve(), merged_output.resolve(), *outputs])) != len(outputs) + 2:
        raise ValueError("base, topic, and merged checkpoints must use distinct paths")

    def train(name: str, data: list[dict[str, Any]], output: Path, settings: dict, initial: Path | None) -> None:
        config = {
            **settings,
            "base_checkpoint": str(initial) if initial else None,
            "data": [
                {
                    "path": str(_path(source["path"], manifest_dir)),
                    "priority": source["priority"],
                    "split": source["split"],
                }
                for source in data
            ],
            "output": str(output),
            "omitted_log": str(output.with_name(f"{output.stem}-omitted.log")),
        }
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{name}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"training {name}" + (f" from {initial}" if initial else " from scratch"), flush=True)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(config_path)],
            cwd=ROOT, check=True,
        )

    if args.expert:
        index, topic = select_topic(topics, args.expert)
        if not base.is_file():
            raise ValueError(f"--expert needs the existing base checkpoint {base}")
        settings = manifest.get("training", {})
        # The config name matches the full run's 1-based "topic-N" naming so a
        # single-expert run reuses the same generated config file.
        train(f"topic-{index + 1}", topic["data"], outputs[index], {**settings, **topic.get("training", {})}, base)
        print(f"expert checkpoint: {outputs[index]}")
        return

    if not args.skip_training:
        settings = manifest.get("training", {})
        if "base_training" in manifest:
            base_training = manifest["base_training"]
            train("base", base_training["data"], base, {**settings, **base_training["training"]}, None)
        for index, (topic, output) in enumerate(zip(topics, outputs, strict=True), 1):
            print(f"topic {index}: {topic['name']}", flush=True)
            train(f"topic-{index}", topic["data"], output, {**settings, **topic.get("training", {})}, base)

    merge = manifest.get("merge", {})
    merge_checkpoints(
        base,
        outputs,
        merged_output,
        method=merge.get("method", "ties"),
        parameters=merge.get("parameters"),
    )
    print(f"merged checkpoint: {merged_output}")


if __name__ == "__main__":
    main()
