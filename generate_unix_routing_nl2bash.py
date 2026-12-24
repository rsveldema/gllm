"""Generate natural-language to git command routing QA records from templates.

Every record maps a phrased request onto a fixed git invocation (show, log,
status, diff, ls-files, branch).  Placeholder revision identifiers (commit
hashes and tags) are resampled every epoch; the git subcommands and flags
stay byte-exact.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name

KINDS = (
    "nl2bash_show_latest",
    "nl2bash_show_hash",
    "nl2bash_show_tag",
    "nl2bash_show_stat_hash",
    "nl2bash_ls_modified",
    "nl2bash_ls_untracked",
    "nl2bash_ls_others_exclude",
    "nl2bash_status_full",
    "nl2bash_status_short",
    "nl2bash_status_branch",
    "nl2bash_status_short_branch",
    "nl2bash_diff_unstaged",
    "nl2bash_diff_staged",
    "nl2bash_log_history",
    "nl2bash_log_graph_oneline",
    "nl2bash_log_graph_decorate",
    "nl2bash_branch_all",
    "nl2bash_branch_current",
)


def _none(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


def _rev(rng: random.Random, used: set[str]) -> dict[str, str]:
    """Placeholder commit hash or tag name of a git show request."""
    return {"rev": bare_name(rng, used)}


_SAMPLERS = {
    "nl2bash_show_latest": _none,
    "nl2bash_show_hash": _rev,
    "nl2bash_show_tag": _rev,
    "nl2bash_show_stat_hash": _rev,
    "nl2bash_ls_modified": _none,
    "nl2bash_ls_untracked": _none,
    "nl2bash_ls_others_exclude": _none,
    "nl2bash_status_full": _none,
    "nl2bash_status_short": _none,
    "nl2bash_status_branch": _none,
    "nl2bash_status_short_branch": _none,
    "nl2bash_diff_unstaged": _none,
    "nl2bash_diff_staged": _none,
    "nl2bash_log_history": _none,
    "nl2bash_log_graph_oneline": _none,
    "nl2bash_log_graph_decorate": _none,
    "nl2bash_branch_all": _none,
    "nl2bash_branch_current": _none,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    question = ENV.get_template("unix_routing_nl2bash/question.j2")
    answer = ENV.get_template("unix_routing_nl2bash/answer.j2")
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
