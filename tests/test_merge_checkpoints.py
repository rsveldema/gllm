from __future__ import annotations

import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from merge_checkpoints import merge_checkpoints
from train import TRAINING_FORMAT
import pytest

pytestmark = pytest.mark.smoke


def _checkpoint(weight: float) -> dict:
    return {
        "training_format": TRAINING_FORMAT,
        "bpe_merges": [],
        "vocabulary": {"<UNK>": 0, "<MASK>": 1},
        "relations": {"<UNK_RELATION>": 0},
        "config": {"hidden_dim": 2, "layers": 1, "relation_bases": 8, "answer_history_width": 8, "answer_memory_slots": 32, "pause_tokens": 4, "max_generated_tokens": 8192, "ffn_multiplier": 2, "candidate_loss_weight": 0.0},
        "trained_answer_tokens": [int(weight)],
        "model_state_dict": {"weight": torch.tensor([weight])},
        "epoch": 1,
        "step": 1,
        "validation_loss": 1.0,
        "validation_accuracy": 0.5,
    }


class MergeCheckpointTests(TestCase):
    def test_merge_uses_base_aware_mergekit_and_writes_inference_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, first, second, output = (root / name for name in ("base.pt", "a.pt", "b.pt", "out.pt"))
            for path, weight in ((base, 0.0), (first, 1.0), (second, 3.0)):
                torch.save(_checkpoint(weight), path)

            def fake_merge(models, method, *, parameters, base):
                self.assertEqual(set(models), {"base", "topic_0", "topic_1"})
                self.assertEqual((method, base), ("ties", "base"))
                self.assertEqual(parameters["weight"], [1.0, 1.0])
                return {"weight": torch.tensor([2.0])}

            package = types.ModuleType("mergekit")
            methods = types.ModuleType("mergekit.merge_methods")
            methods.merge_state_dicts = fake_merge
            with mock.patch.dict(sys.modules, {"mergekit": package, "mergekit.merge_methods": methods}):
                merge_checkpoints(base, [first, second], output)

            result = torch.load(output, map_location="cpu", weights_only=True)
            self.assertEqual(result["model_state_dict"]["weight"].item(), 2.0)
            self.assertEqual(result["trained_answer_tokens"], [0, 1, 3])
            self.assertEqual(result["merge"]["tool"], "mergekit")
            self.assertIsNone(result["validation_loss"])
            self.assertIsNone(result["validation_accuracy"])

    def test_rejects_incompatible_topic_schema(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, topic, other, output = (root / name for name in ("base.pt", "a.pt", "b.pt", "out.pt"))
            torch.save(_checkpoint(0.0), base)
            torch.save(_checkpoint(1.0), topic)
            incompatible = _checkpoint(2.0)
            incompatible["relations"] = {"different": 0}
            torch.save(incompatible, other)
            with self.assertRaisesRegex(ValueError, "differ from the base"):
                merge_checkpoints(base, [topic, other], output)
