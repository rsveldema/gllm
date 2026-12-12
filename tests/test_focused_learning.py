from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import focused_learning


TOPICS = [
    {"name": "tool use", "data": [{"path": "../curriculum_qa/tool_routing.jsonl", "priority": 0, "split": "random"}], "output": "../checkpoints/focused-tools.pt"},
    {"name": "math", "data": [{"path": "../curriculum_qa/math.jsonl", "priority": 10, "split": "random"}], "output": "../checkpoints/focused-math.pt"},
]


class SelectTopicTests(TestCase):
    def test_matches_manifest_name_or_checkpoint_name(self) -> None:
        for requested in ("math", "Math", "focused-math.pt", "focused-math", "math.pt"):
            with self.subTest(requested=requested):
                index, topic = focused_learning.select_topic(TOPICS, requested)
                self.assertEqual((index, topic["name"]), (1, "math"))
        for requested in ("tool use", "tool-use", "focused-tools.pt"):
            with self.subTest(requested=requested):
                index, _ = focused_learning.select_topic(TOPICS, requested)
                self.assertEqual(index, 0)

    def test_unknown_expert_lists_the_available_ones(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown expert 'physics'; available experts: tool use, math"):
            focused_learning.select_topic(TOPICS, "physics")


class ExpertTrainingTests(TestCase):
    def manifest(self, root: Path) -> Path:
        (root / "checkpoints").mkdir()
        manifest = {
            "base_checkpoint": "../checkpoints/focused-base.pt",
            "merged_output": "../checkpoints/focused_merged.pt",
            "training": {"epochs": 6, "batch_size": 4},
            "base_training": {"data": [{"path": "../curriculum_qa/math.jsonl", "priority": 0, "split": "random"}], "training": {"epochs": 6}},
            "topics": TOPICS,
            "merge": {"method": "ties", "parameters": {"weight": [1.0, 1.0]}},
        }
        path = root / "configs/manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_expert_trains_one_topic_from_the_existing_base(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            base = root / "checkpoints/focused-base.pt"
            base.write_bytes(b"checkpoint")
            runs: list[dict] = []

            def record_run(command, **kwargs):
                runs.append(json.loads(Path(command[-1]).read_text(encoding="utf-8")))
                return None

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--expert", "math"]),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
            ):
                focused_learning.main()

            merge.assert_not_called()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["base_checkpoint"], str(base.resolve()))
            self.assertEqual(runs[0]["data"], [{
                "path": str((root / "curriculum_qa/math.jsonl").resolve()),
                "priority": 10,
                "split": "random",
            }])
            self.assertEqual(runs[0]["output"], str(root / "checkpoints/focused-math.pt"))
            self.assertEqual(runs[0]["epochs"], 6)

    def test_expert_requires_the_base_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--expert", "math"]),
                mock.patch.object(focused_learning.subprocess, "run") as run,
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
            ):
                with self.assertRaisesRegex(ValueError, "needs the existing base checkpoint"):
                    focused_learning.main()
            run.assert_not_called()
            merge.assert_not_called()

    def test_full_run_still_trains_the_base_and_merges(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            outputs: list[str] = []

            def record_run(command, **kwargs):
                outputs.append(json.loads(Path(command[-1]).read_text(encoding="utf-8"))["output"])
                return None

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path)]),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
            ):
                focused_learning.main()

            self.assertEqual(len(outputs), 3)
            self.assertEqual([str(path) for path in merge.call_args.args[1]], outputs[1:])

    def test_expert_conflicts_with_skip_training(self) -> None:
        with TemporaryDirectory() as directory:
            manifest_path = self.manifest(Path(directory))
            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path),
                                        "--expert", "math", "--skip-training"]),
                mock.patch("sys.stderr"),
            ):
                with self.assertRaises(SystemExit):
                    focused_learning.main()
