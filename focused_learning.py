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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune topics independently from one base, then merge them with MergeKit."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--skip-training", action="store_true", help="merge existing topic outputs")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    base = _path(manifest["base_checkpoint"], manifest_dir)
    merged_output = _path(manifest["merged_output"], manifest_dir)
    topics = manifest.get("topics")
    if not isinstance(topics, list) or len(topics) < 2:
        raise ValueError("manifest topics must contain at least two entries")

    config_dir = merged_output.parent / ".focused-configs"
    outputs = [_path(topic["output"], manifest_dir).resolve() for topic in topics]
    if len(set([base.resolve(), merged_output.resolve(), *outputs])) != len(outputs) + 2:
        raise ValueError("base, topic, and merged checkpoints must use distinct paths")

    def train(name: str, data: list[str], output: Path, settings: dict, initial: Path | None) -> None:
        config = {
            **settings,
            "base_checkpoint": str(initial) if initial else None,
            "data": [str(_path(path, manifest_dir)) for path in data],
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
