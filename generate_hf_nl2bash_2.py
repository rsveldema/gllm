"""Generate natural-language to bash find and cat QA records from Jinja2 templates.

Find and cat requests are rendered with fresh directory names, extensions,
and file names every epoch; tool names and command structures stay
byte-exact."""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "find_curriculum_qa_java",
    "find_curriculum_qa_jpg",
    "find_grammars_jpg",
    "find_curriculum_qa_log",
    "find_curriculum_qa_mp3",
    "find_curriculum_qa_mp4",
    "find_grammars_pdf",
    "find_grammars_pl",
    "find_curriculum_qa_py",
    "find_grammars_py",
    "find_curriculum_qa_rb",
    "find_curriculum_qa_swp",
    "find_grammars_tex",
    "find_curriculum_qa_texi",
    "find_curriculum_math_txt",
    "find_curriculum_qa_gif",
    "find_curriculum_qa_less",
    "find_grammars_php",
    "find_curriculum_qa_css",
    "find_curriculum_qa_db",
    "find_curriculum_qa_err",
    "find_curriculum_qa_o",
    "find_curriculum_qa_aac",
    "find_configs_c",
    "find_curriculum_qa_h",
    "find_tests_html",
    "find_curriculum_qa_jpg_upper",
    "find_grammars_log",
    "find_grammars_mp3",
    "find_configs_pl",
    "find_configs_php",
    "find_curriculum_qa_png",
    "find_grammars_css",
    "find_curriculum_qa_sqlite",
    "find_curriculum_qa_xml",
    "find_curriculum_qa_zip",
    "find_grammars_ext",
    "find_curriculum_qa_tcl",
    "find_configs_pdf",
    "find_grammars_java",
    "find_configs_java",
    "find_curriculum_algos_txt",
    "find_curriculum_qa_csv",
    "find_grammars_csv",
    "cat_docs_design",
    "cat_configs_train_config",
    "cat_configs_train_qa",
    "cat_configs_train_single_example",
    "cat_configs_train_tool_routing",
    "cat_configs_focused_learning_example",
)


def _find(rng: random.Random, used: set[str]) -> dict[str, str]:
    name = file_name(rng, used)
    return {"dir": bare_name(rng, used), "ext": name.rsplit(".", 1)[-1]}


def _cat(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path": file_name(rng, used)}


_SAMPLERS = {
    "find_curriculum_qa_java": _find,
    "find_curriculum_qa_jpg": _find,
    "find_grammars_jpg": _find,
    "find_curriculum_qa_log": _find,
    "find_curriculum_qa_mp3": _find,
    "find_curriculum_qa_mp4": _find,
    "find_grammars_pdf": _find,
    "find_grammars_pl": _find,
    "find_curriculum_qa_py": _find,
    "find_grammars_py": _find,
    "find_curriculum_qa_rb": _find,
    "find_curriculum_qa_swp": _find,
    "find_grammars_tex": _find,
    "find_curriculum_qa_texi": _find,
    "find_curriculum_math_txt": _find,
    "find_curriculum_qa_gif": _find,
    "find_curriculum_qa_less": _find,
    "find_grammars_php": _find,
    "find_curriculum_qa_css": _find,
    "find_curriculum_qa_db": _find,
    "find_curriculum_qa_err": _find,
    "find_curriculum_qa_o": _find,
    "find_curriculum_qa_aac": _find,
    "find_configs_c": _find,
    "find_curriculum_qa_h": _find,
    "find_tests_html": _find,
    "find_curriculum_qa_jpg_upper": _find,
    "find_grammars_log": _find,
    "find_grammars_mp3": _find,
    "find_configs_pl": _find,
    "find_configs_php": _find,
    "find_curriculum_qa_png": _find,
    "find_grammars_css": _find,
    "find_curriculum_qa_sqlite": _find,
    "find_curriculum_qa_xml": _find,
    "find_curriculum_qa_zip": _find,
    "find_grammars_ext": _find,
    "find_curriculum_qa_tcl": _find,
    "find_configs_pdf": _find,
    "find_grammars_java": _find,
    "find_configs_java": _find,
    "find_curriculum_algos_txt": _find,
    "find_curriculum_qa_csv": _find,
    "find_grammars_csv": _find,
    "cat_docs_design": _cat,
    "cat_configs_train_config": _cat,
    "cat_configs_train_qa": _cat,
    "cat_configs_train_single_example": _cat,
    "cat_configs_train_tool_routing": _cat,
    "cat_configs_focused_learning_example": _cat,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("hf_nl2bash_2/question.j2")
    answer = ENV.get_template("hf_nl2bash_2/answer.j2")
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
