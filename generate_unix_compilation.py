"""Generate compiler and build-tool QA records from Jinja2 templates.

Source files, object files, executables, grammar files, and build directories
are resampled every epoch; compiler names, flags, standards, and numeric
constants stay fixed so each record keeps its original build semantics.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "gcc_basic",
    "cc_object",
    "gcc_optimized",
    "cc_strict_object",
    "gcc_c11_optimized",
    "cc_debug",
    "gpp_cpp20_warnings",
    "gpp_cpp17_optimized",
    "gpp_compile_only",
    "gpp_nested_paths",
    "gpp_nested_optimized",
    "gpp_cpp20_build",
    "make_default",
    "make_test",
    "cmake_configure",
    "cmake_build",
    "cmake_release",
    "bison_basic",
    "bison_named_outputs",
    "bison_report",
    "bison_long_options",
    "yacc_header",
    "yacc_report",
    "yacc_prefix",
    "yacc_basic",
    "clang_format_in_place",
    "clang_format_check",
    "clang_format_lines",
    "clang_format_llvm",
)


def _names(*specs: tuple[str, str | None]):
    """Build a sampler drawing each (variable, extension) pair.

    extension None samples a bare name for directories; any other string
    (including the empty string for an extensionless executable or prefix)
    is passed to file_name.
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
    "gcc_basic": _names(("file_a", "c"), ("file_b", "")),
    "cc_object": _names(("file_a", "c"), ("file_b", "o")),
    "gcc_optimized": _names(("file_a", "c"), ("file_b", "")),
    "cc_strict_object": _names(("file_a", "c"), ("file_b", "o")),
    "gcc_c11_optimized": _names(("file_a", "c"), ("file_b", "")),
    "cc_debug": _names(("file_a", "c"), ("file_b", "")),
    "gpp_cpp20_warnings": _names(("file_a", "cpp"), ("file_b", "")),
    "gpp_cpp17_optimized": _names(("file_a", "cpp"), ("file_b", "")),
    "gpp_compile_only": _names(("file_a", "cpp"), ("file_b", "o")),
    "gpp_nested_paths": _names(
        ("dir_a", None), ("dir_b", None), ("file_a", "cpp"), ("file_b", "o"),
    ),
    "gpp_nested_optimized": _names(
        ("dir_a", None), ("dir_b", None), ("file_a", "cpp"), ("file_b", "o"),
    ),
    "gpp_cpp20_build": _names(("file_a", "cpp"), ("file_b", "")),
    "make_default": _names(),
    "make_test": _names(),
    "cmake_configure": _names(("dir_a", None)),
    "cmake_build": _names(("dir_a", None)),
    "cmake_release": _names(("dir_a", None)),
    "bison_basic": _names(("file_a", "y")),
    "bison_named_outputs": _names(
        ("file_a", "y"), ("file_b", "c"), ("file_c", "h"),
    ),
    "bison_report": _names(("file_a", "y"), ("file_b", "c")),
    "bison_long_options": _names(
        ("file_a", "y"), ("file_b", "c"), ("file_c", "h"),
    ),
    "yacc_header": _names(("file_a", "y")),
    "yacc_report": _names(("file_a", "y")),
    "yacc_prefix": _names(("file_a", "y"), ("file_b", "")),
    "yacc_basic": _names(("file_a", "y")),
    "clang_format_in_place": _names(("file_a", "cpp")),
    "clang_format_check": _names(("file_a", "cpp")),
    "clang_format_lines": _names(("file_a", "cpp")),
    "clang_format_llvm": _names(("file_a", "cpp")),
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_compilation/question.j2")
    answer = ENV.get_template("unix_compilation/answer.j2")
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
