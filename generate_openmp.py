"""Generate OpenMP parallelization QA records from Jinja2 templates.

The committed curriculum uses fixed identifier names; `random_records` renders
fresh function, parameter, array, index, and accumulator names for per-epoch
training, held out from the committed names so the model learns the
parallelization pattern rather than specific symbols. Each record pairs a
serial function holding two loops — an elementwise array increment and a
shared scalar accumulation — with an answer that places the
#pragma omp parallel for directive on the elementwise loop only, in either
loop order.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
CURRICULUM_PATH = ROOT / "curriculum_qa" / "openmp.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "openmp"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)

_NAME_PLACEHOLDERS = ("function", "size", "array", "index", "total")


def _variant(
    function: str, size: str, array: str, index: str, total: str, array_first: bool,
) -> dict[str, object]:
    return {
        "function": function,
        "size": size,
        "array": array,
        "index": index,
        "total": total,
        "array_first": array_first,
    }


STATIC_VARIANTS = (
    _variant("bump_counts", "size", "counts", "i", "total", True),
    _variant("advance_bins", "length", "bins", "j", "total", False),
    _variant("increment_cells", "count", "cells", "k", "total", True),
    _variant("update_slots", "n", "slots", "idx", "total", False),
    _variant("bump_values", "limit", "values", "p", "total", True),
    _variant("increment_scores", "end", "scores", "pos", "total", False),
    _variant("update_levels", "width", "levels", "col", "total", True),
    _variant("increase_weights", "height", "weights", "row", "total", False),
)

_FIXED_NAMES = frozenset(
    variant[name].casefold()
    for variant in STATIC_VARIANTS
    for name in _NAME_PLACEHOLDERS
)
_RESERVED_NAMES = frozenset({"pragma", "omp", "parallel"})


def _render(template: str, **values: object) -> str:
    return _ENV.get_template(template).render(**values).strip()


def _record(variant: dict[str, object]) -> dict[str, object]:
    return {
        "context": [{"text": _render("context.j2", **variant), "type": "code"}],
        "question": _render("question.j2", **variant),
        "answer": _render("answer.j2", **variant),
        "epoch": -1,
        "output_type": "code",
    }


def records() -> list[dict[str, object]]:
    """Render the committed curriculum with its fixed identifier names."""
    return [_record(variant) for variant in STATIC_VARIANTS]


def random_variants(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    """Build fresh identifier sets for epoch-by-epoch regeneration.

    Committed names are excluded so every generated epoch is held out from the
    static curriculum and from earlier epochs.
    """
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used = set(_FIXED_NAMES)
    variants = []
    for _ in range(variants_per_family):
        variant: dict[str, object] = {
            name: random_identifier(rng, used, reserved=_RESERVED_NAMES)
            for name in _NAME_PLACEHOLDERS
        }
        variant["array_first"] = bool(rng.getrandbits(1))
        variants.append(variant)
    return variants


def random_records(seed: int, variants_per_family: int = 3) -> list[dict[str, object]]:
    return [_record(variant) for variant in random_variants(seed, variants_per_family)]


def main() -> None:
    rows = records()
    CURRICULUM_PATH.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} records to {CURRICULUM_PATH}")


if __name__ == "__main__":
    main()
