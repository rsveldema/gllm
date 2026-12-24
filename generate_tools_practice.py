"""Generate tools-practice QA records from Jinja2 templates.

Each of the 69 static tools_practice records becomes one template branch in
original file order. File paths (cat/awk/grep operands) and directory lookup
targets (find directories, git pathspecs) are resampled every epoch; tool
names, flags, glob and regex patterns, numbers, and fixed prose stay
byte-exact. Records without any path operand render static text.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cat_00_readme_md",
    "awk_01_readme_md",
    "grep_02_readme_md",
    "find_03_curriculum_math",
    "git_04_plain",
    "cat_05_docs_design_md",
    "awk_06_docs_design_md",
    "grep_07_docs_design_md",
    "find_08_curriculum_qa",
    "git_09_plain",
    "cat_10_pyproject_toml",
    "awk_11_pyproject_toml",
    "grep_12_pyproject_toml",
    "find_13_curriculum_qa",
    "git_14_plain",
    "cat_15_configs_focused_learning_example_json",
    "awk_16_configs_focused_learning_example_json",
    "grep_17_configs_focused_learning_example_json",
    "find_18_grammars",
    "git_19_configs",
    "cat_20_configs_train_config_json",
    "awk_21_configs_train_config_json",
    "grep_22_configs_train_config_json",
    "find_23_configs",
    "git_24_plain",
    "cat_25_grammars_logic_bnf",
    "awk_26_grammars_logic_bnf",
    "grep_27_grammars_logic_bnf",
    "find_28_src_gllm",
    "git_29_plain",
    "find_30_tests",
    "git_31_plain",
    "find_32_curriculum_algos",
    "git_33_plain",
    "cat_34_curriculum_math_fractions_md",
    "awk_35_curriculum_math_fractions_md",
    "grep_36_curriculum_math_fractions_md",
    "find_37_curriculum_tools",
    "git_38_plain",
    "cat_39_curriculum_math_averages_md",
    "awk_40_curriculum_math_averages_md",
    "grep_41_curriculum_math_averages_md",
    "find_42_curriculum_syntax",
    "git_43_grammars",
    "cat_44_src_gllm_bpe_py",
    "cat_45_tests_test_cli_py",
    "cat_46_score_sh",
    "cat_47_curriculum_qa_tool_curriculum_jsonl",
    "awk_48_readme_md",
    "awk_49_src_gllm_bpe_py",
    "awk_50_configs_train_config_json",
    "awk_51_curriculum_math_averages_md",
    "awk_52_tests_test_cli_py",
    "grep_53_pyproject_toml",
    "grep_54_train_py",
    "grep_55_readme_md",
    "grep_56_cli_py",
    "grep_57_tests_test_train_py",
    "find_58_tests",
    "find_59_src_gllm",
    "find_60_curriculum_tools",
    "find_61_configs",
    "find_62_curriculum_qa",
    "git_63_plain",
    "git_64_plain",
    "git_65_plain",
    "git_66_plain",
    "git_67_plain",
    "git_68_plain",
)


def _path(rng: random.Random, used: set[str]) -> dict[str, str]:
    parts = [bare_name(rng, used) for _ in range(rng.choice((0, 1, 1, 2)))]
    parts.append(file_name(rng, used))
    return {"path": "/".join(parts)}


def _find_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    depth = rng.choice((1, 1, 2, 2, 3))
    return {"dir": "/".join(bare_name(rng, used) for _ in range(depth))}


def _git_dir(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir": bare_name(rng, used)}


def _static(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


_SAMPLERS = {
    "cat_00_readme_md": _path,
    "awk_01_readme_md": _path,
    "grep_02_readme_md": _path,
    "find_03_curriculum_math": _find_dir,
    "git_04_plain": _static,
    "cat_05_docs_design_md": _path,
    "awk_06_docs_design_md": _path,
    "grep_07_docs_design_md": _path,
    "find_08_curriculum_qa": _find_dir,
    "git_09_plain": _static,
    "cat_10_pyproject_toml": _path,
    "awk_11_pyproject_toml": _path,
    "grep_12_pyproject_toml": _path,
    "find_13_curriculum_qa": _find_dir,
    "git_14_plain": _static,
    "cat_15_configs_focused_learning_example_json": _path,
    "awk_16_configs_focused_learning_example_json": _path,
    "grep_17_configs_focused_learning_example_json": _path,
    "find_18_grammars": _find_dir,
    "git_19_configs": _git_dir,
    "cat_20_configs_train_config_json": _path,
    "awk_21_configs_train_config_json": _path,
    "grep_22_configs_train_config_json": _path,
    "find_23_configs": _find_dir,
    "git_24_plain": _static,
    "cat_25_grammars_logic_bnf": _path,
    "awk_26_grammars_logic_bnf": _path,
    "grep_27_grammars_logic_bnf": _path,
    "find_28_src_gllm": _find_dir,
    "git_29_plain": _static,
    "find_30_tests": _find_dir,
    "git_31_plain": _static,
    "find_32_curriculum_algos": _find_dir,
    "git_33_plain": _static,
    "cat_34_curriculum_math_fractions_md": _path,
    "awk_35_curriculum_math_fractions_md": _path,
    "grep_36_curriculum_math_fractions_md": _path,
    "find_37_curriculum_tools": _find_dir,
    "git_38_plain": _static,
    "cat_39_curriculum_math_averages_md": _path,
    "awk_40_curriculum_math_averages_md": _path,
    "grep_41_curriculum_math_averages_md": _path,
    "find_42_curriculum_syntax": _find_dir,
    "git_43_grammars": _git_dir,
    "cat_44_src_gllm_bpe_py": _path,
    "cat_45_tests_test_cli_py": _path,
    "cat_46_score_sh": _path,
    "cat_47_curriculum_qa_tool_curriculum_jsonl": _path,
    "awk_48_readme_md": _path,
    "awk_49_src_gllm_bpe_py": _path,
    "awk_50_configs_train_config_json": _path,
    "awk_51_curriculum_math_averages_md": _path,
    "awk_52_tests_test_cli_py": _path,
    "grep_53_pyproject_toml": _path,
    "grep_54_train_py": _path,
    "grep_55_readme_md": _path,
    "grep_56_cli_py": _path,
    "grep_57_tests_test_train_py": _path,
    "find_58_tests": _find_dir,
    "find_59_src_gllm": _find_dir,
    "find_60_curriculum_tools": _find_dir,
    "find_61_configs": _find_dir,
    "find_62_curriculum_qa": _find_dir,
    "git_63_plain": _static,
    "git_64_plain": _static,
    "git_65_plain": _static,
    "git_66_plain": _static,
    "git_67_plain": _static,
    "git_68_plain": _static,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("tools_practice/question.j2")
    answer = ENV.get_template("tools_practice/answer.j2")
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
