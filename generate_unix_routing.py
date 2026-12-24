"""Generate tool routing QA records from Jinja2 templates.

Natural-language questions are paired with the tool call they should trigger.
Placeholder file names and search words are resampled every epoch; git
subcommands, flags, glob patterns, and proper nouns (PyTorch, Tree-sitter)
stay byte-exact.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "route_git_status",
    "route_git_status_short",
    "route_show_git_status",
    "route_what_is_git_status",
    "route_working_tree_status",
    "route_show_git_status_short",
    "route_what_is_short_status",
    "route_pytorch_grep",
    "route_tree_sitter_grep",
    "route_java_find",
    "route_python_find",
    "route_rust_find",
    "route_is_git_repo",
    "route_show_file",
    "route_grep_foo",
    "route_sed_foo_bar",
    "route_awk_column",
    "route_status_file",
    "route_git_log",
    "route_full_status",
    "route_status_no_abbrev",
    "route_current_status",
    "route_ordinary_status",
    "route_status_s",
    "route_status_branch",
    "route_status_short_branch",
    "route_show_short_branch",
    "route_status_porcelain",
    "route_status_porcelain_v1",
    "route_status_readme",
    "route_status_short_readme",
    "route_status_two_files",
    "route_git_diff",
    "route_git_diff_stat",
    "route_git_diff_cached_stat",
    "route_git_branch",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _foo_file(rng: random.Random, used: set[str]) -> dict[str, str]:
    """foo.txt placeholder file name."""
    return {"file_a": file_name(rng, used, "txt")}


def _foo_word(rng: random.Random, used: set[str]) -> dict[str, str]:
    """foo placeholder search word."""
    return {"word": bare_name(rng, used)}


def _sed_foo_bar(rng: random.Random, used: set[str]) -> dict[str, str]:
    """foo.txt file plus the foo/bar placeholder words of a sed request."""
    return {
        "file_a": file_name(rng, used, "txt"),
        "word_a": bare_name(rng, used),
        "word_b": bare_name(rng, used),
    }


def _readme(rng: random.Random, used: set[str]) -> dict[str, str]:
    """README.md path operand."""
    return {"file_a": file_name(rng, used, "md")}


def _two_files(rng: random.Random, used: set[str]) -> dict[str, str]:
    """README.md and cli.py path operands."""
    return {
        "file_a": file_name(rng, used, "md"),
        "file_b": file_name(rng, used, "py"),
    }


_SAMPLERS = {
    "route_git_status": _none,
    "route_git_status_short": _none,
    "route_show_git_status": _none,
    "route_what_is_git_status": _none,
    "route_working_tree_status": _none,
    "route_show_git_status_short": _none,
    "route_what_is_short_status": _none,
    "route_pytorch_grep": _none,
    "route_tree_sitter_grep": _none,
    "route_java_find": _none,
    "route_python_find": _none,
    "route_rust_find": _none,
    "route_is_git_repo": _none,
    "route_show_file": _foo_file,
    "route_grep_foo": _foo_word,
    "route_sed_foo_bar": _sed_foo_bar,
    "route_awk_column": _foo_file,
    "route_status_file": _foo_file,
    "route_git_log": _none,
    "route_full_status": _none,
    "route_status_no_abbrev": _none,
    "route_current_status": _none,
    "route_ordinary_status": _none,
    "route_status_s": _none,
    "route_status_branch": _none,
    "route_status_short_branch": _none,
    "route_show_short_branch": _none,
    "route_status_porcelain": _none,
    "route_status_porcelain_v1": _none,
    "route_status_readme": _readme,
    "route_status_short_readme": _readme,
    "route_status_two_files": _two_files,
    "route_git_diff": _none,
    "route_git_diff_stat": _none,
    "route_git_diff_cached_stat": _none,
    "route_git_branch": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_routing/question.j2")
    answer = ENV.get_template("unix_routing/answer.j2")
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
