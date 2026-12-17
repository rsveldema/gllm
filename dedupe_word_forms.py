#!/projects/gllm/.venv/bin/python
"""Fold case-variant quoted terminals in simple_english.bnf to one canonical form.

Writes grammars/word_forms.csv (from,to) for the patcher and rewrites the
grammar so each casefold group of quoted terminals keeps only its lowercase
form. Pure alternation rules that become fully redundant after the fold are
dropped. Proper handling of structured rules: quoted terminals are replaced
in place; nothing else about the rule changes.

Run after editing the grammar's word lists:
    ./dedupe_word_forms.py
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BNF = ROOT / "grammars" / "simple_english.bnf"
CSV = ROOT / "grammars" / "word_forms.csv"

QUOTED = re.compile(r'"((?:\\.|[^"\\])*)"')
RULE = re.compile(r"^(?P<lhs>[A-Za-z_][A-Za-z0-9_]*) ::=(?P<rhs>.*)$")
ALTERNATION = re.compile(r'^[A-Za-z_][A-Za-z0-9_]* ::= (?:"(?:\\.|[^"\\])*"(?: \| "(?:\\.|[^"\\])*")*)$')


def canonical_of(value: str) -> str | None:
    lowered = value.lower()
    return lowered if lowered != value else None


def main() -> int:
    lines = BNF.read_text(encoding="utf-8").splitlines()

    groups: dict[str, set[str]] = defaultdict(set)
    for line in lines:
        if line.lstrip().startswith("#"):
            continue
        for value in QUOTED.findall(line):
            groups[value.lower()].add(value)

    forms: dict[str, str] = {}
    for lowered, members in sorted(groups.items()):
        # Single letters stay untouched: bare capitals are variables and
        # sentence-initial "I"/"A" must keep their shape.
        if len(lowered) < 2:
            continue
        for member in sorted(members):
            if member != lowered:
                forms[member] = lowered

    with CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["from", "to"])
        writer.writerows(sorted(forms.items()))

    seen: dict[str, set[str]] = defaultdict(set)
    out: list[str] = []
    for line in lines:
        if not line.lstrip().startswith("#"):
            line = QUOTED.sub(lambda match: f'"{forms.get(match.group(1), match.group(1))}"', line)

        match = ALTERNATION.match(line)
        if match is None:
            out.append(line)
            continue
        lhs, _, alternatives = line.partition(" ::= ")
        canonical_alternatives: list[str] = []
        for alternative in alternatives.split(" | "):
            value = QUOTED.fullmatch(alternative).group(1)
            if value not in canonical_alternatives:
                canonical_alternatives.append(value)
        fresh = [value for value in canonical_alternatives if value not in seen[lhs]]
        if not fresh:
            continue
        seen[lhs].update(canonical_alternatives)
        out.append(f"{lhs} ::= " + " | ".join(f'"{value}"' for value in canonical_alternatives))

    BNF.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(forms)} word forms folded into {CSV.name}, grammar rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
