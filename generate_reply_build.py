"""Generate compiler, make, CMake, and clang-format tool-reply QA records.

Source, object, executable, and target names are resampled every epoch;
diagnostic numbers, flags, and fixed phrases stay byte-exact so each record
keeps its original semantics. Names are shared across the context reply,
question, and answer via one variant dict per record.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "build_hello_ok",
    "build_hello_error",
    "build_hello_warn",
    "compile_obj_debug",
    "compile_strict_err",
    "build_optimized",
    "build_missing_src",
    "build_cpp20",
    "compile_cpp_warn",
    "compile_obj_nolink",
    "make_default_build",
    "make_no_makefile",
    "make_up_to_date",
    "make_test_pass",
    "make_test_fail",
    "cmake_config_ok",
    "cmake_no_lists",
    "cmake_build_parallel",
    "clangformat_inplace",
    "clangformat_check_fail",
    "clangformat_check_ok",
    "clangformat_stdout",
)


def _empty(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _exe_c(rng: random.Random, used: set[str]) -> dict[str, str]:
    # hello.c / hello shape: the executable derives from the source base.
    base = bare_name(rng, used)
    return {"src": f"{base}.c", "exe": base}


def _obj_c(rng: random.Random, used: set[str]) -> dict[str, str]:
    # packet_reader.c / packet_reader.o shape.
    base = bare_name(rng, used)
    return {"src": f"{base}.c", "obj": f"{base}.o"}


def _src_c(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"src": file_name(rng, used, "c")}


def _src_c_exe(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"src": file_name(rng, used, "c"), "exe": bare_name(rng, used)}


def _src_cpp(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"src": file_name(rng, used, "cpp")}


def _src_cpp_exe(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"src": file_name(rng, used, "cpp"), "exe": bare_name(rng, used)}


def _obj_cpp(rng: random.Random, used: set[str]) -> dict[str, str]:
    # parse_tree.cpp / parse_tree.o shape.
    base = bare_name(rng, used)
    return {"src": f"{base}.cpp", "obj": f"{base}.o"}


def _src_cpp_obj_dirs(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "src": file_name(rng, used, "cpp"),
        "obj": file_name(rng, used, "o"),
        "dir_a": bare_name(rng, used),
        "dir_b": bare_name(rng, used),
    }


def _cpp_exe(rng: random.Random, used: set[str]) -> dict[str, str]:
    # app.cpp / app shape: the executable derives from the source base.
    base = bare_name(rng, used)
    return {"src": f"{base}.cpp", "exe": base}


def _target(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"target": bare_name(rng, used)}


_SAMPLERS = {
    "build_hello_ok": _exe_c,
    "build_hello_error": _exe_c,
    "build_hello_warn": _exe_c,
    "compile_obj_debug": _obj_c,
    "compile_strict_err": _obj_c,
    "build_optimized": _src_c_exe,
    "build_missing_src": _src_c,
    "build_cpp20": _src_cpp_exe,
    "compile_cpp_warn": _obj_cpp,
    "compile_obj_nolink": _src_cpp_obj_dirs,
    "make_default_build": _cpp_exe,
    "make_no_makefile": _empty,
    "make_up_to_date": _target,
    "make_test_pass": _empty,
    "make_test_fail": _empty,
    "cmake_config_ok": _empty,
    "cmake_no_lists": _empty,
    "cmake_build_parallel": _target,
    "clangformat_inplace": _src_cpp,
    "clangformat_check_fail": _src_cpp,
    "clangformat_check_ok": _src_cpp,
    "clangformat_stdout": _src_cpp,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("reply_build/question.j2")
    answer = ENV.get_template("reply_build/answer.j2")
    context = ENV.get_template("reply_build/context.j2")
    rows: list[dict] = []
    for kind in KINDS:
        for _ in range(variants_per_family):
            variant = _SAMPLERS[kind](rng, used)
            rows.append({
                "context": [{
                    "type": "tool_reply",
                    "text": context.render(kind=kind, **variant),
                }],
                "question": question.render(kind=kind, **variant).strip(),
                "answer": answer.render(kind=kind, **variant).strip(),
                "epoch": -1,
                "output_type": "prose",
            })
    return rows
