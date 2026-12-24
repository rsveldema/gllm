"""Generate natural-language to bash grep regex QA records from Jinja2 templates.

Grep requests are rendered with fresh file paths and search patterns every
epoch; the pattern JSON-escaped form stays in sync inside the tool
payload, and tool names stay byte-exact."""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "grep_regex_01",
    "grep_regex_02",
    "grep_regex_03",
    "grep_regex_04",
    "grep_regex_05",
    "grep_regex_06",
    "grep_regex_07",
    "grep_regex_08",
    "grep_regex_09",
    "grep_regex_10",
    "grep_regex_11",
    "grep_regex_12",
    "grep_regex_13",
    "grep_regex_14",
    "grep_regex_15",
    "grep_regex_16",
    "grep_regex_17",
    "grep_regex_18",
    "grep_regex_19",
    "grep_regex_20",
    "grep_regex_21",
    "grep_regex_22",
    "grep_regex_23",
    "grep_regex_24",
    "grep_regex_25",
    "grep_regex_26",
    "grep_regex_27",
    "grep_regex_28",
    "grep_regex_29",
    "grep_regex_30",
    "grep_regex_31",
    "grep_regex_32",
    "grep_regex_33",
    "grep_regex_34",
    "grep_regex_35",
    "grep_regex_36",
    "grep_regex_37",
    "grep_regex_38",
    "grep_regex_39",
    "grep_regex_40",
    "grep_regex_41",
    "grep_regex_42",
    "grep_regex_43",
    "grep_regex_44",
    "grep_regex_45",
    "grep_regex_46",
    "grep_regex_47",
    "grep_regex_48",
)


def _grep_regex(rng: random.Random, used: set[str]) -> dict[str, str]:
    pattern = bare_name(rng, used)
    escaped = pattern.replace("\\", "\\\\").replace('"', '\\"')
    return {"path": file_name(rng, used), "pattern": pattern, "pattern_esc": escaped}


_SAMPLERS = {
    "grep_regex_01": _grep_regex,
    "grep_regex_02": _grep_regex,
    "grep_regex_03": _grep_regex,
    "grep_regex_04": _grep_regex,
    "grep_regex_05": _grep_regex,
    "grep_regex_06": _grep_regex,
    "grep_regex_07": _grep_regex,
    "grep_regex_08": _grep_regex,
    "grep_regex_09": _grep_regex,
    "grep_regex_10": _grep_regex,
    "grep_regex_11": _grep_regex,
    "grep_regex_12": _grep_regex,
    "grep_regex_13": _grep_regex,
    "grep_regex_14": _grep_regex,
    "grep_regex_15": _grep_regex,
    "grep_regex_16": _grep_regex,
    "grep_regex_17": _grep_regex,
    "grep_regex_18": _grep_regex,
    "grep_regex_19": _grep_regex,
    "grep_regex_20": _grep_regex,
    "grep_regex_21": _grep_regex,
    "grep_regex_22": _grep_regex,
    "grep_regex_23": _grep_regex,
    "grep_regex_24": _grep_regex,
    "grep_regex_25": _grep_regex,
    "grep_regex_26": _grep_regex,
    "grep_regex_27": _grep_regex,
    "grep_regex_28": _grep_regex,
    "grep_regex_29": _grep_regex,
    "grep_regex_30": _grep_regex,
    "grep_regex_31": _grep_regex,
    "grep_regex_32": _grep_regex,
    "grep_regex_33": _grep_regex,
    "grep_regex_34": _grep_regex,
    "grep_regex_35": _grep_regex,
    "grep_regex_36": _grep_regex,
    "grep_regex_37": _grep_regex,
    "grep_regex_38": _grep_regex,
    "grep_regex_39": _grep_regex,
    "grep_regex_40": _grep_regex,
    "grep_regex_41": _grep_regex,
    "grep_regex_42": _grep_regex,
    "grep_regex_43": _grep_regex,
    "grep_regex_44": _grep_regex,
    "grep_regex_45": _grep_regex,
    "grep_regex_46": _grep_regex,
    "grep_regex_47": _grep_regex,
    "grep_regex_48": _grep_regex,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("hf_nl2bash_regex/question.j2")
    answer = ENV.get_template("hf_nl2bash_regex/answer.j2")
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
