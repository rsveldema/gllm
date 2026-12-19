"""Shared Jasmine/Jinja rendering for static code-example datasets.

Each dataset places one Jinja template per family/language/question under
``templates/<package>/``. Static records stay deterministic for the held-out
split, while ``random_records`` re-renders every family with fresh function,
parameter, class, field, and local names each epoch.
"""

from __future__ import annotations

import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
_RESERVED = frozenset({
    "and", "as", "assert", "async", "await", "auto", "bool", "break", "case",
    "catch", "char", "class", "const", "continue", "default", "def", "delete",
    "do", "double", "else", "enum", "extends", "false", "final", "float", "for",
    "from", "global", "goto", "if", "import", "in", "inline", "int", "is",
    "lambda", "let", "long", "mod", "mut", "namespace", "new", "none",
    "nonlocal", "not", "null", "nullptr", "operator", "or", "pass", "private",
    "protected", "pub", "public", "raise", "return", "self", "short", "signed",
    "sizeof", "static", "str", "struct", "super", "switch", "template", "this",
    "throw", "true", "try", "typedef", "typename", "unsigned", "use", "using",
    "vec", "virtual", "void", "volatile", "while", "with", "yield", "i32",
    "i64", "usize", "u64", "list", "dict", "set", "std", "vector", "string",
    "map", "queue", "stack", "deque", "unordered_map", "unordered_set",
})


class CodeTemplateDataset:
    """Render and randomize one static Jinja-backed code dataset."""

    def __init__(self, package: str, families: dict[str, dict]):
        self.package = package
        self.families = families
        self.env = Environment(
            loader=FileSystemLoader(ROOT / "templates" / package),
            undefined=StrictUndefined,
            keep_trailing_newline=True,
            autoescape=False,
        )
        self._fixed_names = frozenset(
            value.casefold()
            for spec in families.values()
            for value in spec["static"].values()
            if isinstance(value, str)
        )

    def _render_record(self, family: str, variant: dict[str, str]) -> dict[str, object]:
        spec = self.families[family]
        values = {**spec["static"], **variant}
        source_text = None
        source_suffix = spec.get("source_suffix")
        if source_suffix:
            source_text = self.env.get_template(
                f"{family}.source.{source_suffix}.j2"
            ).render(**values)
        question_template = spec.get("question_template", f"{family}.question.j2")
        question = self.env.get_template(question_template).render(
            source=source_text or "", **values,
        )
        context = []
        if spec.get("context"):
            assert source_text is not None
            context = [{"type": "code", "text": source_text}]
        answer = self.env.get_template(
            f"{family}.{spec['suffix']}.j2"
        ).render(**values)
        return {
            "context": context,
            "question": question,
            "answer": answer,
            "epoch": -1,
            "output_type": "code",
        }

    def _render(self, variants: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
        return [
            self._render_record(family, variant)
            for family, family_variants in variants.items()
            for variant in family_variants
        ]

    def records(self, split: str = "train") -> list[dict[str, object]]:
        if split not in {"train", "validation"}:
            raise ValueError(f"unknown split: {split}")
        static = {
            family: [dict(spec["static"])]
            for family, spec in self.families.items()
        }
        return self._render(static)

    def random_variants(
        self, seed: int, variants_per_family: int = 3,
    ) -> dict[str, list[dict[str, str]]]:
        if type(variants_per_family) is not int or variants_per_family <= 0:
            raise ValueError("variants_per_family must be a positive integer")
        rng = random.Random(seed)
        used = set(self._fixed_names) | set(_RESERVED)
        generated: dict[str, list[dict[str, str]]] = {}
        for family, spec in self.families.items():
            pascal = frozenset(spec.get("pascal", ()))
            family_variants = []
            for _ in range(variants_per_family):
                family_variants.append({
                    placeholder: random_identifier(
                        rng, used, pascal=placeholder in pascal, reserved=_RESERVED,
                    )
                    for placeholder in spec["placeholders"]
                })
            generated[family] = family_variants
        return generated

    def random_records(
        self, seed: int, variants_per_family: int = 3,
    ) -> list[dict[str, object]]:
        return self._render(self.random_variants(seed, variants_per_family))
