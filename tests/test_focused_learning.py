from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import focused_learning

TOPICS = [
    {"name": "tool use", "base_replay": ["../curriculum_qa/tool_routing.jsonl"], "data": [{"path": "../curriculum_qa/tool_routing.jsonl", "priority": 0, "split": "random", "grammar": "general"}], "output": "../checkpoints/focused-tools.pt"},
    {"name": "math", "base_replay_priority": 0, "base_replay": ["../curriculum_qa/math_practice.jsonl"], "data": [{"path": "../curriculum_qa/math_practice.jsonl", "priority": 10, "split": "random", "grammar": "general"}], "output": "../checkpoints/focused-math.pt"},
]
import pytest

pytestmark = pytest.mark.comprehensive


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
    def test_default_manifest_has_one_base_checkpoint(self) -> None:
        manifest = json.loads(
            (focused_learning.ROOT / "configs/focused-learning-MoE.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(len(manifest["base_stages"]), 1)
        self.assertEqual(
            manifest["base_stages"][0]["output"], manifest["base_checkpoint"]
        )

    def manifest(self, root: Path) -> Path:
        (root / "checkpoints").mkdir()
        manifest = {
            "base_checkpoint": "../checkpoints/focused-base-basic-prose.pt",
            "merged_output": "../checkpoints/focused_merged.pt",
            "base_replay_priority": 20,
            "training": {"epochs": 6, "batch_size": 4, "adamw_learning_rate": 0.0001, "muon_learning_rate": 0.02, "patience": 3},
            "base_stages": [
                {
                    "name": "prerequisites",
                    "output": "../checkpoints/focused-base-prerequisites.pt",
                    "data": [{"path": "../curriculum_qa/tool_routing.jsonl", "priority": 0, "split": "random", "grammar": "general"}],
                    "training": {"epochs": 2, "adamw_learning_rate": 0.001, "muon_learning_rate": 0.02, "patience": None},
                },
                {
                    "name": "basic math",
                    "output": "../checkpoints/focused-base-basic-math.pt",
                    "data": [{"path": "../curriculum_qa/math_practice.jsonl", "priority": 10, "split": "random", "grammar": "general"}],
                    "training": {"epochs": 3, "adamw_learning_rate": 0.001, "muon_learning_rate": 0.02, "patience": None},
                },
                {
                    "name": "basic prose",
                    "output": "../checkpoints/focused-base-basic-prose.pt",
                    "data": [{"path": "../curriculum_qa/greetings.jsonl", "priority": 0, "split": "random", "grammar": "general"}],
                    "training": {"epochs": 4, "adamw_learning_rate": 0.001, "muon_learning_rate": 0.02, "patience": None},
                },
            ],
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
            base = root / "checkpoints/focused-base-basic-prose.pt"
            base.write_bytes(b"checkpoint")
            runs: list[dict] = []

            def record_run(command, **kwargs):
                runs.append(json.loads(Path(command[-1]).read_text(encoding="utf-8")))

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--expert", "math"]),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
            ):
                focused_learning.main()

            merge.assert_not_called()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["base_checkpoint"], str(base.resolve()))
            self.assertEqual(runs[0]["data"], [
                {
                    "path": str((root / "curriculum_qa/math_practice.jsonl").resolve()),
                    "priority": 0,
                    "split": "random",
                    "grammar": "general",
                },
            ])
            self.assertEqual(runs[0]["output"], str(root / "checkpoints/focused-math.pt"))
            self.assertEqual(runs[0]["epochs"], 6)
            self.assertEqual(runs[0]["adamw_learning_rate"], 0.0001)
            self.assertEqual(runs[0]["muon_learning_rate"], 0.02)
            self.assertEqual(runs[0]["patience"], 3)

    def test_expert_requires_the_base_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--expert", "math"]),
                mock.patch.object(focused_learning.subprocess, "run") as run,
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
                self.assertRaisesRegex(ValueError, "needs the existing base checkpoint"),
            ):
                focused_learning.main()
            run.assert_not_called()
            merge.assert_not_called()

    def test_full_run_trains_ordered_base_stages_then_experts_and_merges(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            runs: list[dict] = []

            def record_run(command, **kwargs):
                runs.append(json.loads(Path(command[-1]).read_text(encoding="utf-8")))

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path)]),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints") as merge,
            ):
                focused_learning.main()

            self.assertEqual(len(runs), 5)
            base = root / "checkpoints/focused-base-basic-prose.pt"
            stage_1 = root / "checkpoints/focused-base-prerequisites.pt"
            stage_2 = root / "checkpoints/focused-base-basic-math.pt"
            self.assertEqual(
                [(run["output"], run["base_checkpoint"], run["epochs"], run["adamw_learning_rate"]) for run in runs[:3]],
                [
                    (str(stage_1), None, 2, 0.001),
                    (str(stage_2), str(stage_1), 3, 0.001),
                    (str(base), str(stage_2), 4, 0.001),
                ],
            )
            self.assertTrue(all(run["base_checkpoint"] == str(base) for run in runs[3:]))
            self.assertTrue(all(run["adamw_learning_rate"] == 0.0001 for run in runs[3:]))
            self.assertTrue(all(run["patience"] == 3 for run in runs[3:]))
            self.assertTrue(all(run["patience"] is None for run in runs[:3]))
            self.assertEqual([str(path) for path in merge.call_args.args[1]], [run["output"] for run in runs[3:]])

    def test_resume_reuses_completed_outputs_resumes_snapshots_and_starts_later_stages(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            checkpoints = root / "checkpoints"
            stage_1 = checkpoints / "focused-base-prerequisites.pt"
            stage_2 = checkpoints / "focused-base-basic-math.pt"
            stage_1.write_bytes(b"completed")
            stage_2.with_name(f"{stage_2.name}.resume-20260101T000000000000Z.pt").write_bytes(
                b"snapshot"
            )
            runs: list[tuple[list[str], dict]] = []

            def record_run(command, **kwargs):
                runs.append((command, json.loads(Path(command[-1]).read_text(encoding="utf-8"))))

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--resume"]),
                mock.patch.object(focused_learning, "snapshot_completed", return_value=False),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints"),
            ):
                focused_learning.main()

            self.assertEqual(len(runs), 8)
            preflights = [run for run in runs if "--check-data" in run[0]]
            training = [run for run in runs if "--check-data" not in run[0]]
            self.assertEqual(len(preflights), 4)
            self.assertEqual(training[0][1]["output"], str(stage_2))
            self.assertIn("--resume", training[0][0])
            self.assertTrue(
                all("--resume" not in command for command, _config in training[1:])
            )

    def test_completed_snapshot_is_reused_without_launching_training(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "model.pt.resume-20260101T000000000000Z.pt"
            torch_snapshot = {
                "resume_format": 2,
                "epoch": 6,
                "epoch_progress": None,
                "stale_epochs": 0,
                "config": {"epochs": 6, "patience": None},
            }
            focused_learning.torch.save(torch_snapshot, snapshot)

            self.assertTrue(focused_learning.snapshot_completed(snapshot, {"epochs": 6}))
            self.assertFalse(focused_learning.snapshot_completed(snapshot, {"epochs": 7}))

    def test_epoch_generators_forward_to_generated_config(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = self.manifest(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["topics"][1]["epoch_generators"] = [
                {
                    "name": "coding_algorithms",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
                {
                    "name": "file_io",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
                {
                    "name": "design_patterns",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
            ]
            manifest["topics"][1]["training"] = {
                "bpe_exclude": [
                    "curriculum_qa/coding_file_io_train.jsonl",
                    "curriculum_qa/coding_run_requests.jsonl",
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            (root / "checkpoints/focused-base-basic-prose.pt").write_bytes(b"checkpoint")
            runs: list[dict] = []

            def record_run(command, **kwargs):
                runs.append(json.loads(Path(command[-1]).read_text(encoding="utf-8")))

            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path), "--expert", "math"]),
                mock.patch.object(focused_learning.subprocess, "run", side_effect=record_run),
                mock.patch.object(focused_learning, "merge_checkpoints"),
            ):
                focused_learning.main()

            self.assertEqual(runs[0]["epoch_generators"], [
                {
                    "name": "coding_algorithms",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
                {
                    "name": "file_io",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
                {
                    "name": "design_patterns",
                    "priority": 0,
                    "grammar": "general",
                    "variants": 3,
                },
            ])
            self.assertEqual(
                runs[0]["bpe_exclude"],
                [
                    "curriculum_qa/coding_file_io_train.jsonl",
                    "curriculum_qa/coding_run_requests.jsonl",
                ],
            )

    def test_expert_conflicts_with_skip_training(self) -> None:
        with TemporaryDirectory() as directory:
            manifest_path = self.manifest(Path(directory))
            with (
                mock.patch("sys.argv", ["focused_learning.py", str(manifest_path),
                                        "--expert", "math", "--skip-training"]),
                mock.patch("sys.stderr"),self.assertRaises(SystemExit)
            ):
                focused_learning.main()
