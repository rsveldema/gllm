import unittest

import torch

from diagnose_prose_fit import infer_copy_width, load_records
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytestmark = pytest.mark.smoke


class DiagnoseProseFitTests(unittest.TestCase):
    def test_infer_copy_width_reads_head_shape(self) -> None:
        state = {
            "copy_start_head.weight": torch.zeros(128, 1536),
            "copy_start_head.bias": torch.zeros(128),
        }
        self.assertEqual(infer_copy_width(state), 128)
        state["copy_start_head.weight"] = torch.zeros(256, 1536)
        self.assertEqual(infer_copy_width(state), 256)

    def test_load_records_validates_and_limits(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(
                '{"question": "Q1?", "answer": "A1.", "context": []}\n'
                '{"question": "Q2?", "answer": "A2.", "context": []}\n'
                '{"question": "Q3?", "answer": "A3.", "context": []}\n',
                encoding="utf-8",
            )
            self.assertEqual(len(load_records(path, 0)), 3)
            self.assertEqual(len(load_records(path, 2)), 2)
            path.write_text('{"question": "", "answer": "A."}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_records(path, 0)


if __name__ == "__main__":
    unittest.main()
