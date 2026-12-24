"""Shared helpers for the per-epoch unix tool QA generators.

Every unix tool corpus is rendered from Jinja2 templates with fresh file,
directory, user, and group names sampled every epoch so the model cannot
memorize a static set of operand names. Semantic constants (tool names,
flags, options, signals, keys) stay fixed in the templates.
"""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent

ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)

DEFAULT_EXTENSIONS = (
    "txt", "log", "md", "pdf", "bin", "dat", "json", "csv", "ini", "xml", "yaml",
)


def file_name(
    rng: random.Random, used: set[str], extension: str | None = None,
) -> str:
    """Sample a fresh file name.

    extension None picks from DEFAULT_EXTENSIONS; an empty string means no
    extension at all.
    """
    name = random_identifier(rng, used)
    if extension is None:
        extension = rng.choice(DEFAULT_EXTENSIONS)
    if extension:
        name = f"{name}.{extension}"
    return name


def bare_name(rng: random.Random, used: set[str]) -> str:
    """Sample a fresh extensionless name for directories, users, and groups."""
    return random_identifier(rng, used)
