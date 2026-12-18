"""Generate Python and C++ file I/O QA records.

The generator produces matching simple examples for plain files, JSON files,
and CSV files. Static records provide deterministic seed coverage; each epoch
can generate fresh function/local names, filenames, and file contents so the
model learns to copy values from the question instead of memorizing examples.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from generator_names import random_identifier

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "curriculum_qa" / "coding_file_io_train.jsonl"
VALIDATION_PATH = ROOT / "curriculum_qa" / "coding_file_io_validation.jsonl"
_ENV = Environment(
    loader=FileSystemLoader(ROOT / "templates" / "file_io"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    autoescape=False,
)
_LANGUAGE_SUFFIXES = {"Python": "py", "C++": "cpp"}


def _code_template(language: str, family: str):
    return _ENV.get_template(f"{family}.{_LANGUAGE_SUFFIXES[language]}.j2")


def _question_template(family: str):
    return _ENV.get_template(f"{family}.question.j2")

_FAMILY_PLACEHOLDERS = {
    "read_file": ("fn", "handle", "content", "filename"),
    "write_file": ("fn", "handle", "filename", "text"),
    "append_file": ("fn", "handle", "filename", "text"),
    "create_empty_file": ("fn", "handle", "filename"),
    "create_empty_json": ("fn", "handle", "filename"),
    "read_json": ("fn", "handle", "content", "filename"),
    "write_json": ("fn", "handle", "filename", "key", "value"),
    "open_csv": ("fn", "handle", "header", "filename"),
    "read_csv": ("fn", "handle", "filename", "row", "rows"),
    "write_csv": ("fn", "handle", "filename", "first", "second", "v1", "v2"),
}
_FILENAME_EXTENSIONS = {
    "read_file": "txt",
    "write_file": "txt",
    "append_file": "txt",
    "create_empty_file": "txt",
    "create_empty_json": "json",
    "read_json": "json",
    "write_json": "json",
    "open_csv": "csv",
    "read_csv": "csv",
    "write_csv": "csv",
}

_SYLLABLES = (
    "ba", "be", "bi", "bo", "ca", "ce", "co", "da", "de", "di", "do", "fa",
    "fe", "fi", "fo", "ga", "ge", "gi", "go", "ha", "he", "hi", "ho", "ka",
    "ke", "ki", "ko", "la", "le", "li", "lo", "ma", "me", "mi", "mo", "na",
    "ne", "ni", "no", "pa", "pe", "pi", "po", "ra", "re", "ri", "ro", "sa",
    "se", "si", "so", "ta", "te", "ti", "to", "va", "ve", "vi", "vo", "wa",
    "we", "wi", "wo", "za", "ze", "zi", "zo",
)
_TEXT_WORDS = (
    "amber", "bright", "calm", "cedar", "clear", "early", "fresh", "green",
    "quiet", "river", "silver", "warm",
)


def _variant(**values: str) -> dict[str, str]:
    return values


def _random_name(rng: random.Random, used: set[str]) -> str:
    return random_identifier(rng, used, reserved=_FIXED_NAMES)


def _random_filename(rng: random.Random, used: set[str], extension: str) -> str:
    while True:
        stem = _random_name(rng, used)
        name = f"{stem}.{extension}"
        if name not in used:
            used.add(name)
            return name


def _random_text(rng: random.Random, used: set[str]) -> str:
    while True:
        text = " ".join(rng.sample(_TEXT_WORDS, 2))
        if text not in used:
            used.add(text)
            return text


def _random_variant(
    rng: random.Random, family: str, used: set[str],
) -> dict[str, str]:
    extension = _FILENAME_EXTENSIONS[family]
    variant: dict[str, str] = {}
    for placeholder in _FAMILY_PLACEHOLDERS[family]:
        if placeholder == "filename":
            variant[placeholder] = _random_filename(rng, used, extension)
        elif placeholder in {"text", "value"}:
            variant[placeholder] = _random_text(rng, used)
        elif placeholder in {"first", "second", "v1", "v2", "key"}:
            variant[placeholder] = _random_name(rng, used)
        else:
            variant[placeholder] = _random_name(rng, used)
    return variant


def random_variants(
    seed: int, variants_per_family: int = 3,
) -> dict[str, list[dict[str, str]]]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set(_FIXED_NAMES)
    return {
        family: [
            _random_variant(rng, family, used)
            for _ in range(variants_per_family)
        ]
        for family in _FAMILY_PLACEHOLDERS
    }


TRAIN_VARIANTS = {
    "read_file": [
        _variant(fn="load_notes", handle="note_file", content="note_text", filename="notes.txt"),
        _variant(fn="read_memo", handle="memo_file", content="memo_text", filename="memo.txt"),
    ],
    "write_file": [
        _variant(fn="save_notes", handle="note_file", filename="notes.txt", text="quiet river"),
        _variant(fn="write_memo", handle="memo_file", filename="memo.txt", text="bright cedar"),
    ],
    "append_file": [
        _variant(fn="add_note", handle="note_file", filename="notes.txt", text="fresh amber"),
        _variant(fn="append_memo", handle="memo_file", filename="memo.txt", text="clear river"),
    ],
    "create_empty_file": [
        _variant(fn="new_notes", handle="note_file", filename="notes.txt"),
        _variant(fn="new_memo", handle="memo_file", filename="memo.txt"),
    ],
    "create_empty_json": [
        _variant(fn="new_data", handle="data_file", filename="data.json"),
        _variant(fn="new_config", handle="config_file", filename="config.json"),
    ],
    "read_json": [
        _variant(fn="load_json", handle="data_file", content="json_data", filename="data.json"),
        _variant(fn="read_config", handle="config_file", content="config_data", filename="config.json"),
    ],
    "write_json": [
        _variant(fn="save_json", handle="data_file", filename="data.json", key="color", value="warm amber"),
        _variant(fn="write_config", handle="config_file", filename="config.json", key="theme", value="bright cedar"),
    ],
    "open_csv": [
        _variant(fn="open_table", handle="table_file", header="table_header", filename="table.csv"),
        _variant(fn="open_report", handle="report_file", header="report_header", filename="report.csv"),
    ],
    "read_csv": [
        _variant(fn="read_table", handle="table_file", filename="table.csv", row="table_row", rows="table_rows"),
        _variant(fn="read_report", handle="report_file", filename="report.csv", row="report_row", rows="report_rows"),
    ],
    "write_csv": [
        _variant(fn="save_table", handle="table_file", filename="table.csv", first="name", second="color", v1="amber", v2="cedar"),
        _variant(fn="write_report", handle="report_file", filename="report.csv", first="item", second="state", v1="river", v2="green"),
    ],
}

VALIDATION_VARIANTS = {
    "read_file": [
        _variant(fn="report_text", handle="report_stream", content="report_data", filename="archive.txt"),
    ],
    "write_file": [
        _variant(fn="write_text", handle="write_stream", filename="archive.txt", text="silver moon"),
    ],
    "append_file": [
        _variant(fn="extend_text", handle="extend_stream", filename="archive.txt", text="green valley"),
    ],
    "create_empty_file": [
        _variant(fn="new_file", handle="new_stream", filename="archive.txt"),
    ],
    "create_empty_json": [
        _variant(fn="new_json", handle="new_stream", filename="archive.json"),
    ],
    "read_json": [
        _variant(fn="load_report", handle="json_stream", content="report_data", filename="archive.json"),
    ],
    "write_json": [
        _variant(fn="write_json", handle="write_stream", filename="archive.json", key="status", value="silver river"),
    ],
    "open_csv": [
        _variant(fn="open_spreadsheet", handle="csv_stream", header="csv_header", filename="archive.csv"),
    ],
    "read_csv": [
        _variant(fn="load_spreadsheet", handle="csv_stream", filename="archive.csv", row="csv_row", rows="csv_rows"),
    ],
    "write_csv": [
        _variant(fn="write_spreadsheet", handle="write_stream", filename="archive.csv", first="entry", second="value", v1="early", v2="calm"),
    ],
}


_FIXED_NAMES = frozenset(
    value.casefold()
    for variants_by_family in (TRAIN_VARIANTS, VALIDATION_VARIANTS)
    for family_variants in variants_by_family.values()
    for variant in family_variants
    for value in variant.values()
)


def _render_records(variants: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for family, family_variants in variants.items():
        for language in ("Python", "C++"):
            template = _code_template(language, family)
            for variant in family_variants:
                output.append({
                    "context": [],
                    "question": _question_template(family).render(
                        language=language, **variant,
                    ),
                    "answer": template.render(**variant),
                    "epoch": -1,
                    "output_type": "code",
                })
    return output


def records(split: str) -> list[dict[str, object]]:
    variants = TRAIN_VARIANTS if split == "train" else VALIDATION_VARIANTS
    return _render_records(variants)


def random_records(
    seed: int, variants_per_family: int = 3,
) -> list[dict[str, object]]:
    return _render_records(random_variants(seed, variants_per_family))


def main() -> None:
    for path, split in ((TRAIN_PATH, "train"), (VALIDATION_PATH, "validation")):
        rows = records(split)
        path.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        print(f"wrote {len(rows)} records to {path}")


if __name__ == "__main__":
    main()
