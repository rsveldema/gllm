from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from train import TRAINING_FORMAT

COMPATIBILITY_KEYS = ("training_format", "bpe_merges", "vocabulary", "relations")
BASE_AWARE_METHODS = {
    "arcee_fusion", "breadcrumbs", "breadcrumbs_ties", "dare_linear", "dare_ties",
    "della", "della_linear", "model_stock", "nearswap", "sce", "slerp",
    "task_arithmetic", "ties",
}


def _load(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"{path}: not a GLLM model checkpoint")
    if checkpoint.get("training_format") != TRAINING_FORMAT:
        raise ValueError(f"{path}: incompatible graph format; retrain with the current trainer")
    return checkpoint


def _trained_answer_tokens(checkpoint: dict[str, Any], path: Path) -> set[int]:
    if "trained_answer_tokens" not in checkpoint:
        raise ValueError(
            f"{path}: checkpoint has no trained answer token record; retrain it with the current trainer"
        )
    return set(checkpoint["trained_answer_tokens"])


def merge_checkpoints(
    base_path: Path,
    topic_paths: list[Path],
    output: Path,
    *,
    method: str = "ties",
    parameters: dict[str, Any] | None = None,
) -> None:
    if len(topic_paths) < 2:
        raise ValueError("at least two topic checkpoints are required")
    base = _load(base_path)
    topics = [_load(path) for path in topic_paths]
    for path, topic in zip(topic_paths, topics, strict=True):
        if any(topic.get(key) != base.get(key) for key in COMPATIBILITY_KEYS):
            raise ValueError(f"{path}: tokenizer, vocabulary, or relations differ from the base")
        if (
            any(topic["config"].get(key) != base["config"].get(key) for key in ("hidden_dim", "layers", "layer_loop", "layer_gates", "relation_bases", "answer_history_width", "answer_memory_slots", "pause_tokens", "max_generated_tokens", "ffn_multiplier"))
            or bool(topic["config"]["candidate_loss_weight"]) != bool(base["config"]["candidate_loss_weight"])
        ):
            raise ValueError(f"{path}: model architecture differs from the base")
    trained_answer_tokens = _trained_answer_tokens(base, base_path)
    for path, topic in zip(topic_paths, topics, strict=True):
        trained_answer_tokens.update(_trained_answer_tokens(topic, path))

    try:
        from mergekit.merge_methods import merge_state_dicts
    except ImportError as exc:
        raise RuntimeError("MergeKit is required; install the project dependencies first") from exc

    merge_parameters = parameters or {}
    if method == "ties" and not merge_parameters:
        merge_parameters = {"weight": [1.0] * len(topics), "density": 0.5, "normalize": True}
    models = {f"topic_{index}": topic["model_state_dict"] for index, topic in enumerate(topics)}
    merge_base = None
    if method in BASE_AWARE_METHODS:
        models = {"base": base["model_state_dict"], **models}
        merge_base = "base"
    with torch.no_grad():
        merged_state = merge_state_dicts(
            models,
            method,
            parameters=merge_parameters,
            base=merge_base,
        )

    payload = deepcopy(base)
    payload["trained_answer_tokens"] = sorted(trained_answer_tokens)
    payload["model_state_dict"] = {name: tensor.detach().cpu() for name, tensor in merged_state.items()}
    payload["epoch"] = 0
    payload["step"] = 0
    payload["validation_loss"] = None
    payload["validation_accuracy"] = None
    payload["merge"] = {
        "tool": "mergekit",
        "method": method,
        "base": str(base_path),
        "topics": [str(path) for path in topic_paths],
        "parameters": merge_parameters,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge independently fine-tuned GLLM checkpoints with MergeKit.")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", default="ties")
    parser.add_argument("--parameters", type=json.loads, default=None, help="MergeKit parameters as JSON")
    parser.add_argument("topics", nargs="+", type=Path)
    args = parser.parse_args()
    merge_checkpoints(args.base, args.topics, args.output, method=args.method, parameters=args.parameters)
    print(f"merged checkpoint: {args.output}")


if __name__ == "__main__":
    main()
