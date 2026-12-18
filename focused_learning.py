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


def merge_data_sources(
    groups: list[list[dict[str, Any]]], manifest_dir: Path,
) -> list[dict[str, Any]]:
    """Combine base replay and expert sources without training a path twice."""
    merged: dict[Path, dict[str, Any]] = {}
    for group in groups:
        for source in group:
            path = _path(source["path"], manifest_dir).resolve()
            setting = {
                "path": source["path"], "priority": source["priority"],
                "split": source["split"], "grammar": source["grammar"],
            }
            if path in merged:
                previous = merged[path]
                if previous["split"] != setting["split"]:
                    raise ValueError(
                        f"conflicting data splits for {path}: "
                        f"{previous['split']} and {setting['split']}"
                    )
                continue
            merged[path] = setting
    return list(merged.values())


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
    base_stages = manifest.get("base_stages", [])
    base_replay_priority = manifest.get("base_replay_priority")
    if type(base_replay_priority) is not int:
        raise ValueError("manifest base_replay_priority must be an integer")
    base_data = merge_data_sources([stage["data"] for stage in base_stages], manifest_dir)
    base_by_path = {_path(source["path"], manifest_dir).resolve(): source for source in base_data}

    def topic_data(topic: dict[str, Any]) -> list[dict[str, Any]]:
        replay_priority = topic.get("base_replay_priority", base_replay_priority)
        if type(replay_priority) is not int:
            raise ValueError(f"topic {topic['name']!r} base_replay_priority must be an integer")
        replay = topic.get("base_replay")
        if not isinstance(replay, list) or any(not isinstance(path, str) for path in replay):
            raise ValueError(f"topic {topic['name']!r} base_replay must be a list of paths")
        selected = []
        for value in replay:
            path = _path(value, manifest_dir).resolve()
            if path not in base_by_path:
                raise ValueError(f"topic {topic['name']!r} replays non-base data {path}")
            selected.append({**base_by_path[path], "priority": replay_priority})
        return merge_data_sources([selected, topic["data"]], manifest_dir)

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
                    "grammar": source["grammar"],
                }
                for source in data
            ],
            "output": str(output),
            "omitted_log": str(output.with_name(f"{output.stem}-omitted.log")),
        }
        if "epoch_generators" in settings:
            config["epoch_generators"] = settings["epoch_generators"]
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{name}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"training {name}" + (f" from {initial}" if initial else " from scratch"), flush=True)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "train.py"), "--config", str(config_path)],
            cwd=ROOT, check=True,
        )

    def stage_settings(section: dict[str, Any]) -> dict[str, Any]:
        merged = {**settings, **section.get("training", {})}
        if "epoch_generators" in section:
            merged["epoch_generators"] = section["epoch_generators"]
        return merged

    if args.expert:
        index, topic = select_topic(topics, args.expert)
        if not base.is_file():
            raise ValueError(f"--expert needs the existing base checkpoint {base}")
        settings = manifest.get("training", {})
        # The config name matches the full run's 1-based "topic-N" naming so a
        # single-expert run reuses the same generated config file.
        train(f"topic-{index + 1}", topic_data(topic), outputs[index], stage_settings(topic), base)
        print(f"expert checkpoint: {outputs[index]}")
        return

    if not args.skip_training:
        settings = manifest.get("training", {})
        if base_stages:
            if not isinstance(base_stages, list):
                raise ValueError("manifest base_stages must be a list")
            previous: Path | None = None
            for index, stage in enumerate(base_stages, 1):
                if not isinstance(stage, dict) or not stage.get("name"):
                    raise ValueError(f"base stage {index} must have a name")
                if not isinstance(stage.get("output"), str) or not stage["output"].strip():
                    raise ValueError(f"base stage {index} must have an output checkpoint path")
                output = _path(stage["output"], manifest_dir)
                if index == len(base_stages) and output.resolve() != base.resolve():
                    raise ValueError("the final base stage output must equal base_checkpoint")
                print(f"base stage {index}/{len(base_stages)}: {stage['name']}", flush=True)
                train(
                    f"base-{_expert_key(str(stage['name']))}",
                    stage["data"],
                    output,
                    stage_settings(stage),
                    previous,
                )
                previous = output
        for index, (topic, output) in enumerate(zip(topics, outputs, strict=True), 1):
            print(f"topic {index}: {topic['name']}", flush=True)
            train(f"topic-{index}", topic_data(topic), output, stage_settings(topic), base)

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
