"""Generate natural-language to bash tool QA records from Jinja2 templates.

Cat, git, grep, find, and awk requests are rendered with fresh file names,
directory names, and search patterns every epoch; tool names, flags, and
command structures stay byte-exact."""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cat_readme",
    "git_show",
    "git_ls_files_modified",
    "git_ls_files_others",
    "git_ls_files_others_exclude_standard",
    "git_status",
    "git_status_short",
    "git_status_branch",
    "git_status_short_branch",
    "cat_train",
    "git_diff",
    "git_diff_staged",
    "cat_cli",
    "grep_design_pattern",
    "git_log",
    "git_log_oneline_graph",
    "git_log_oneline_decorate_all_graph",
    "find_curriculum_qa_ext",
    "git_branch_all",
    "git_branch_show_current",
    "awk_field5",
    "find_curriculum_qa_mov",
    "find_curriculum_qa_c",
    "find_curriculum_qa_conf",
    "find_curriculum_qa_ini",
    "find_curriculum_qa_bash",
    "find_curriculum_qa_xbm",
    "find_curriculum_qa_html",
    "find_curriculum_qa_js",
    "find_grammars_js",
    "find_curriculum_qa_pdf",
    "find_curriculum_qa_php",
    "find_curriculum_qa_tex",
    "find_curriculum_qa_txt",
    "find_grammars_txt",
    "find_configs_txt",
    "find_tests_txt",
    "cat_visualize",
    "cat_pyproject",
    "find_grammars_html",
    "find_curriculum_qa_pl",
    "find_curriculum_qa_scm",
    "find_curriculum_qa_rmv",
    "find_curriculum_qa_axvw",
    "find_grammars_c",
    "find_grammars_conf",
    "find_curriculum_qa_data",
    "find_curriculum_qa_dbf",
    "find_configs_html",
    "find_grammars_ini",
)


def _cat(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path": file_name(rng, used)}


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _grep(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path": file_name(rng, used), "pattern": bare_name(rng, used)}


def _find(rng: random.Random, used: set[str]) -> dict[str, str]:
    name = file_name(rng, used)
    return {"dir": bare_name(rng, used), "ext": name.rsplit(".", 1)[-1]}


_SAMPLERS = {
    "cat_readme": _cat,
    "git_show": _none,
    "git_ls_files_modified": _none,
    "git_ls_files_others": _none,
    "git_ls_files_others_exclude_standard": _none,
    "git_status": _none,
    "git_status_short": _none,
    "git_status_branch": _none,
    "git_status_short_branch": _none,
    "cat_train": _cat,
    "git_diff": _none,
    "git_diff_staged": _none,
    "cat_cli": _cat,
    "grep_design_pattern": _grep,
    "git_log": _none,
    "git_log_oneline_graph": _none,
    "git_log_oneline_decorate_all_graph": _none,
    "find_curriculum_qa_ext": _find,
    "git_branch_all": _none,
    "git_branch_show_current": _none,
    "awk_field5": _cat,
    "find_curriculum_qa_mov": _find,
    "find_curriculum_qa_c": _find,
    "find_curriculum_qa_conf": _find,
    "find_curriculum_qa_ini": _find,
    "find_curriculum_qa_bash": _find,
    "find_curriculum_qa_xbm": _find,
    "find_curriculum_qa_html": _find,
    "find_curriculum_qa_js": _find,
    "find_grammars_js": _find,
    "find_curriculum_qa_pdf": _find,
    "find_curriculum_qa_php": _find,
    "find_curriculum_qa_tex": _find,
    "find_curriculum_qa_txt": _find,
    "find_grammars_txt": _find,
    "find_configs_txt": _find,
    "find_tests_txt": _find,
    "cat_visualize": _cat,
    "cat_pyproject": _cat,
    "find_grammars_html": _find,
    "find_curriculum_qa_pl": _find,
    "find_curriculum_qa_scm": _find,
    "find_curriculum_qa_rmv": _find,
    "find_curriculum_qa_axvw": _find,
    "find_grammars_c": _find,
    "find_grammars_conf": _find,
    "find_curriculum_qa_data": _find,
    "find_curriculum_qa_dbf": _find,
    "find_configs_html": _find,
    "find_grammars_ini": _find,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("hf_nl2bash_1/question.j2")
    answer = ENV.get_template("hf_nl2bash_1/answer.j2")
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
