import json
from dataclasses import asdict
from pathlib import Path

import pytest

import dump_epoch_records
import train

pytestmark = pytest.mark.smoke


def _write_config(path: Path, generators: list[dict], seed: int = 7) -> None:
    path.write_text(json.dumps({"epoch_generators": generators}), encoding="utf-8")


def test_dump_matches_the_training_epoch_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.json"
    _write_config(config, [
        {"name": "fact_lookup", "priority": 0, "grammar": "general", "variants": 8},
    ])
    output = tmp_path / "epoch1.jsonl"
    monkeypatch.setattr("sys.argv", [
        "dump_epoch_records.py", "--config", str(config),
        "--epoch", "1", "--seed", "7", "--output", str(output),
    ])
    dump_epoch_records.main()

    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    expected = [
        asdict(example)
        for group in train._generated_example_groups(
            train.EpochGenerator("fact_lookup", 0, "general", 8), 1, 7, {},
        )
        for example in group
    ]
    assert lines == expected
    assert len(lines) == 8
    assert all(line["source"].startswith("generated:fact_lookup:1:") for line in lines)


def test_dump_generator_filter_selects_one_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.json"
    _write_config(config, [
        {"name": "fact_lookup", "priority": 0, "grammar": "general", "variants": 4},
        {"name": "wikipedia", "priority": 0, "grammar": "general", "variants": 2},
    ])
    output = tmp_path / "epoch2.jsonl"
    monkeypatch.setattr("sys.argv", [
        "dump_epoch_records.py", "--config", str(config), "--epoch", "2",
        "--seed", "7", "--generator", "wikipedia", "--output", str(output),
    ])
    dump_epoch_records.main()

    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    expected = [
        asdict(example)
        for group in train._generated_example_groups(
            train.EpochGenerator("wikipedia", 0, "general", 2), 2, 7, {},
        )
        for example in group
    ]
    assert lines == expected
    assert lines
    assert all(line["source"].startswith("generated:wikipedia:2:") for line in lines)


def test_dump_rejects_unknown_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.json"
    _write_config(config, [
        {"name": "fact_lookup", "priority": 0, "grammar": "general", "variants": 4},
    ])
    monkeypatch.setattr("sys.argv", [
        "dump_epoch_records.py", "--config", str(config), "--epoch", "1",
        "--generator", "nonexistent", "--output", str(tmp_path / "out.jsonl"),
    ])
    with pytest.raises(SystemExit):
        dump_epoch_records.main()
