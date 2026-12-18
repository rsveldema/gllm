"""Input file discovery and validation for QA training data."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

STDERR_LOGGER = logging.getLogger("gllm.train.stderr")


@dataclass(frozen=True)
class InputFile:
    path: Path


def excluded(
    path: Path,
    excluded_dirs: tuple[Path, ...],
    skipped_dirs: set[Path],
) -> bool:
    resolved = path.resolve()
    for directory in excluded_dirs:
        if resolved.is_relative_to(directory):
            skipped_dirs.add(directory)
            return True
    return False


def _input_files(
    inputs: list[Path],
    skip_unreadable: bool = False,
    omitted_log: TextIO | None = None,
    *,
    excluded_dirs: tuple[Path, ...] = (),
    extensions: frozenset[str] = frozenset(),
) -> list[InputFile]:
    files: set[Path] = set()
    skipped_dirs: set[Path] = set()

    for input_path in inputs:
        if input_path.is_file():
            if not excluded(input_path, excluded_dirs, skipped_dirs):
                files.add(input_path.resolve())
        elif input_path.is_dir():
            if excluded(input_path, excluded_dirs, skipped_dirs):
                continue
            for root, dirs, names in os.walk(input_path):
                directory = Path(root)
                dirs[:] = [
                    name for name in dirs
                    if not name.startswith(".")
                    and not excluded(directory / name, excluded_dirs, skipped_dirs)
                ]
                for name in names:
                    path = directory / name
                    if (
                        not name.startswith(".")
                        and path.is_file()
                        and not excluded(path, excluded_dirs, skipped_dirs)
                    ):
                        files.add(path.resolve())
        else:
            raise FileNotFoundError(f"data path does not exist: {input_path}")

    for path in sorted(skipped_dirs):
        STDERR_LOGGER.warning("Skipping excluded directory: %s", path)
        if omitted_log is not None:
            omitted_log.write(f"excluded directory: {path}\n")
    if extensions:
        unsupported = sorted(path for path in files if path.suffix.lower() not in extensions)
        for path in unsupported:
            STDERR_LOGGER.warning("Skipping unsupported extension: %s", path)
            if omitted_log is not None:
                omitted_log.write(f"unsupported extension: {path}\n")
        files.difference_update(unsupported)

    if not files:
        raise ValueError("the data paths contain no files")

    sources: list[InputFile] = []
    for path in sorted(files):
        try:
            content = path.read_bytes()
            text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            if not skip_unreadable:
                raise ValueError(f"data file is not UTF-8: {path}") from exc
            message = f"skipping non-UTF-8 data file: {path}"
            STDERR_LOGGER.warning("%s", message)
            if omitted_log is not None:
                omitted_log.write(message + "\n")
            continue
        if not text.strip():
            if omitted_log is not None:
                omitted_log.write(f"empty data file: {path}\n")
            continue
        if path.suffix.lower() != ".jsonl":
            raise ValueError(f"training data must be JSONL QA: {path}")
        sources.append(InputFile(path))
    return sources
