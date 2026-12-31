import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def pytest_addoption(parser):
    group = parser.getgroup("checkpoint scoring")
    group.addoption("--checkpoint", default="checkpoints/curriculum.pt", help="checkpoint to score")
    group.addoption("--count", type=int, default=10, help="number of scoring questions")
    group.addoption("--questions", default="curriculum_qa/world_history.jsonl", help="fixed scoring questions JSONL")
    group.addoption("--score-log", default="checkpoints/score.trace.jsonl", help="raw model trace JSONL")
    group.addoption("--threads", type=_positive_int, default=1,
                    help="PyTorch CPU threads per scoring process (default: 1)")
    group.addoption("--max-generated-tokens", type=_positive_int, default=None,
                    help="cap generated tokens per answer (default: checkpoint value)")


def _is_controller(config) -> bool:
    return not hasattr(config, "workerinput") and "PYTEST_XDIST_WORKER" not in os.environ


def _trace_parts(path: Path) -> list[Path]:
    return sorted(path.parent.glob(f"{path.name}.gw*"))


def pytest_sessionstart(session):
    # Drop stale per-worker trace parts from earlier xdist runs.
    if not _is_controller(session.config):
        return
    path = ROOT / session.config.getoption("--score-log")
    for part in _trace_parts(path):
        part.unlink()


def pytest_sessionfinish(session, exitstatus):
    # Merge per-worker trace parts into the configured score log.
    if not _is_controller(session.config):
        return
    path = ROOT / session.config.getoption("--score-log")
    parts = _trace_parts(path)
    if not parts:
        return
    with path.open("w", encoding="utf-8") as merged:
        for part in parts:
            merged.write(part.read_text(encoding="utf-8"))
            part.unlink()
