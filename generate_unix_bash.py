"""Generate Unix shell tool QA records from Jinja2 templates.

File names, directory names, and paths are resampled every epoch; tool names,
flags, numeric constants, and shell fixed phrases stay byte-exact so each
record keeps its original command semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "bash_syntax_check",
    "bash_jsonl_line_count",
    "bash_read_loop",
    "bash_strict_mode",
    "wc_line_count",
    "wc_word_count_path",
    "wc_byte_count",
    "wc_total_counts",
    "head_config_lines",
    "head_two_files",
    "head_byte_count",
    "tail_source_lines",
    "tail_log_lines",
    "tail_byte_count",
    "wc_tee_count",
    "find_test_files",
    "append_review_line",
    "bash_check_tee",
)


def _names(*specs: tuple[str, str | None]):
    """Build a sampler drawing each (variable, extension) pair.

    extension None samples a bare name for directories; any other string
    (including the empty string for no extension) is passed to file_name.
    """
    def sample(rng: random.Random, used: set[str]) -> dict[str, str]:
        variant: dict[str, str] = {}
        for variable, extension in specs:
            if extension is None:
                variant[variable] = bare_name(rng, used)
            else:
                variant[variable] = file_name(rng, used, extension)
        return variant
    return sample


_SAMPLERS = {
    "bash_syntax_check": _names(("file_a", "sh")),
    "bash_jsonl_line_count": _names(("dir_a", None)),
    "bash_read_loop": _names(("file_a", "md")),
    "bash_strict_mode": _names(),
    "wc_line_count": _names(("file_a", "log")),
    "wc_word_count_path": _names(
        ("dir_a", None), ("dir_b", None), ("file_a", "md"),
    ),
    "wc_byte_count": _names(("file_a", "toml")),
    "wc_total_counts": _names(("file_a", "md"), ("file_b", "toml")),
    "head_config_lines": _names(("dir_a", None), ("file_a", "json")),
    "head_two_files": _names(("file_a", "md"), ("file_b", "toml")),
    "head_byte_count": _names(("file_a", "log")),
    "tail_source_lines": _names(("file_a", "py")),
    "tail_log_lines": _names(("file_a", "log")),
    "tail_byte_count": _names(("file_a", "md")),
    "wc_tee_count": _names(("file_a", "md"), ("file_b", "txt")),
    "find_test_files": _names(("dir_a", None), ("file_a", "txt")),
    "append_review_line": _names(("file_a", "log")),
    "bash_check_tee": _names(("file_a", "sh"), ("file_b", "txt")),
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_bash/question.j2")
    answer = ENV.get_template("unix_bash/answer.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "code",
            })
    return rows
