"""Generate Unix tool curriculum QA records from Jinja2 templates.

File and directory paths that serve as lookup targets are resampled every
epoch; tool names, flags, glob patterns, grep patterns, URLs, and fixed
phrases stay byte-exact so each record keeps its original command semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "curr_branch_show_current",
    "curr_awk_logic_field",
    "curr_awk_arithmetic_field",
    "curr_curl_fetch",
    "curr_wget_fetch",
    "curr_find_python",
    "curr_status_short",
    "curr_find_bnf",
    "curr_find_java",
    "curr_find_jsonl",
    "curr_show_latest_commit",
    "curr_grep_classes",
    "curr_find_logic_datasets",
    "curr_find_markdown",
    "curr_py_unique_words",
    "curr_py_positional_words",
    "curr_grep_python_version",
    "curr_read_fractions",
    "curr_read_logic_grammar",
    "curr_read_manifest",
    "curr_read_readme",
    "curr_log_oneline",
    "curr_grep_script_mentions",
    "curr_diff_cached_names",
    "curr_grep_batch_size",
    "curr_diff_stat",
    "curr_ls_files_others",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _fetch(rng: random.Random, used: set[str]) -> dict[str, str]:
    """example.com host of the curl/wget fetch URL."""
    return {"host": file_name(rng, used, "com")}


def _awk_logic(rng: random.Random, used: set[str]) -> dict[str, str]:
    """curriculum/logic.txt path."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "txt")}


def _awk_arithmetic(rng: random.Random, used: set[str]) -> dict[str, str]:
    """curriculum/math/arithmetic.txt path."""
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "file_a": file_name(rng, used, "txt"),
    }


def _find_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    """Single lookup directory (grammars, curriculum_qa)."""
    return {"dir_a": bare_name(rng, used)}


def _find_dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    """Two-level lookup directory (curriculum/algos, curriculum/math)."""
    return {"dir_a": bare_name(rng, used), "dir_b": bare_name(rng, used)}


def _grep_classes(rng: random.Random, used: set[str]) -> dict[str, str]:
    """tests/test_train.py path."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "py")}


def _find_logic(rng: random.Random, used: set[str]) -> dict[str, str]:
    """curriculum_qa directory plus the logic filename prefix."""
    return {"dir_a": bare_name(rng, used), "prefix": bare_name(rng, used)}


def _readme(rng: random.Random, used: set[str]) -> dict[str, str]:
    """README.md file name."""
    return {"file_a": file_name(rng, used, "md")}


def _pyproject(rng: random.Random, used: set[str]) -> dict[str, str]:
    """pyproject.toml file name."""
    return {"file_a": file_name(rng, used, "toml")}


def _fractions(rng: random.Random, used: set[str]) -> dict[str, str]:
    """curriculum/math/fractions.md path."""
    return {
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
        "file_a": file_name(rng, used, "md"),
    }


def _logic_grammar(rng: random.Random, used: set[str]) -> dict[str, str]:
    """grammars/logic.bnf path."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "bnf")}


def _manifest(rng: random.Random, used: set[str]) -> dict[str, str]:
    """configs/focused-learning.example.json path."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "json")}


def _script_mentions(rng: random.Random, used: set[str]) -> dict[str, str]:
    """continue_curriculum.sh script name plus the README.md grep path.

    The grep pattern escapes the script's dot for regex use and JSON-escapes
    the backslash, so the variant carries both the plain script name and its
    JSON-text pattern form.
    """
    script = file_name(rng, used, "sh")
    return {
        "script": script,
        "pattern": script.replace(".", "\\\\."),
        "file_a": file_name(rng, used, "md"),
    }


def _train_config(rng: random.Random, used: set[str]) -> dict[str, str]:
    """configs/train-config.json path."""
    return {"dir_a": bare_name(rng, used), "file_a": file_name(rng, used, "json")}


_SAMPLERS = {
    "curr_branch_show_current": _none,
    "curr_awk_logic_field": _awk_logic,
    "curr_awk_arithmetic_field": _awk_arithmetic,
    "curr_curl_fetch": _fetch,
    "curr_wget_fetch": _fetch,
    "curr_find_python": _none,
    "curr_status_short": _none,
    "curr_find_bnf": _find_dir,
    "curr_find_java": _find_dirs,
    "curr_find_jsonl": _find_dir,
    "curr_show_latest_commit": _none,
    "curr_grep_classes": _grep_classes,
    "curr_find_logic_datasets": _find_logic,
    "curr_find_markdown": _find_dirs,
    "curr_py_unique_words": _readme,
    "curr_py_positional_words": _readme,
    "curr_grep_python_version": _pyproject,
    "curr_read_fractions": _fractions,
    "curr_read_logic_grammar": _logic_grammar,
    "curr_read_manifest": _manifest,
    "curr_read_readme": _readme,
    "curr_log_oneline": _none,
    "curr_grep_script_mentions": _script_mentions,
    "curr_diff_cached_names": _none,
    "curr_grep_batch_size": _train_config,
    "curr_diff_stat": _none,
    "curr_ls_files_others": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_curriculum/question.j2")
    answer = ENV.get_template("unix_curriculum/answer.j2")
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
