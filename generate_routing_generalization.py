"""Generate paraphrased tool-routing QA records from Jinja2 templates.

The scorer's reproduction cases match questions in this corpus exactly, so
anchor_records() always emits the original records (plus the two reproduction
phrasings the static file was missing). random_records() adds fresh
name-varied variants of every record shape on top of those anchors.
"""

from __future__ import annotations

import random

from generate_unix_common import ENV, bare_name, file_name

KINDS = (
    "cat_changelog",
    "cat_release",
    "awk_field",
    "awk_column",
    "grep_regex",
    "grep_pattern",
    "find_glob",
    "find_named",
    "git_porcelain",
    "git_log",
    "uniq_colors",
    "uniq_cities",
    "head_license",
    "head_server",
    "wc_main",
    "wc_events",
    "zcat_access",
    "zcat_db",
    "cmp_images",
    "cmp_build",
    "diff_before",
    "diff_expected",
    "unzip_release",
    "unzip_artifacts",
    "strings_server",
    "strings_firmware",
    "clangformat_llvm",
    "clangformat_chromium",
    "type_ll",
    "type_printf",
    "which_node",
    "which_ruby",
    "ulimit_openfiles",
    "ulimit_query",
    "cp_settings",
    "cp_notes",
    "yq_replicas",
    "yq_image",
    "grep_scorer",
    "find_scorer",
)

# Original name values per kind. anchor_records() renders these so the scorer's
# reproduction questions stay in the corpus byte-exactly.
ORIGINAL_VARS = {
    "cat_changelog": {"file_a": "CHANGELOG.md"},
    "cat_release": {"path_a": "scripts/release.sh"},
    "awk_field": {"file_a": "inventory.txt"},
    "awk_column": {"path_a": "data/report.txt"},
    "grep_regex": {"path_a": "src/models.py", "pattern": "^class "},
    "grep_pattern": {"path_a": "docs/guide.md", "pattern": "TODO|FIXME"},
    "find_glob": {"dir_a": "src", "glob_a": "*_test.go"},
    "find_named": {"dir_a": "examples", "glob_a": "package-*.json"},
    "git_porcelain": {},
    "git_log": {},
    "uniq_colors": {"file_a": "colors.txt"},
    "uniq_cities": {"file_a": "cities.txt"},
    "head_license": {"file_a": "LICENSE"},
    "head_server": {"path_a": "logs/server.log"},
    "wc_main": {"path_a": "src/main.rs"},
    "wc_events": {"path_a": "data/events.csv"},
    "zcat_access": {"file_a": "access.log.gz"},
    "zcat_db": {"path_a": "snapshots/db.sql.gz"},
    "cmp_images": {"file_a": "image-a.bin", "file_b": "image-b.bin"},
    "cmp_build": {"path_a": "build/first.dat", "path_b": "build/second.dat"},
    "diff_before": {"file_a": "before.ini", "file_b": "after.ini"},
    "diff_expected": {"file_a": "expected.txt", "file_b": "actual.txt"},
    "unzip_release": {"file_a": "release.zip"},
    "unzip_artifacts": {"path_a": "artifacts/site.zip"},
    "strings_server": {"path_a": "build/server"},
    "strings_firmware": {"file_a": "firmware.bin"},
    "clangformat_llvm": {"file_a": "widget.cc", "style": "LLVM"},
    "clangformat_chromium": {"file_a": "service.cpp", "style": "Chromium"},
    "type_ll": {"cmd_a": "ll"},
    "type_printf": {"cmd_a": "printf"},
    "which_node": {"cmd_a": "node"},
    "which_ruby": {"cmd_a": "ruby"},
    "ulimit_openfiles": {},
    "ulimit_query": {},
    "cp_settings": {"file_a": "settings.toml", "file_b": "settings.toml.bak"},
    "cp_notes": {"file_a": "notes.md", "file_b": "notes-copy.md"},
    "yq_replicas": {
        "key_a": "replicas", "parent_a": "database", "file_a": "deploy.yaml",
        "query": ".database.replicas",
    },
    "yq_image": {
        "parent_a": "container", "file_a": "service.yml", "query": ".container.tag",
    },
    "grep_scorer": {"path_a": "docs/guide.md", "pattern": "TODO|FIXME"},
    "find_scorer": {"dir_a": "examples", "glob_a": "package-*.json"},
}

PATTERNS = (
    "TODO", "class ", "[A-Z]{3,}", "[0-9]+", "^$", "NOTE|WARN", "TODO|FIXME",
    "^export ",
)
GLOBS = (
    "*_test.go", "package-*.json", "manifest-*.yaml", "response-??.json",
    "*.json", "re*.cpp", "lo*.md", "simple4.cpp",
)
STYLES = ("LLVM", "Chromium", "Mozilla", "GNU", "Google", "WebKit")


def _record(kind: str, variant: dict[str, str]) -> dict:
    question = ENV.get_template("routing_generalization/question.j2")
    answer = ENV.get_template("routing_generalization/answer.j2")
    return {
        "context": [],
        "question": question.render(kind=kind, **variant).strip(),
        "answer": answer.render(kind=kind, **variant).strip(),
        "epoch": -1,
        "output_type": "code",
    }


def anchor_records() -> list[dict]:
    """The original records, identical every epoch (scorer reproduction)."""
    return [_record(kind, ORIGINAL_VARS[kind]) for kind in KINDS]


def _file(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used)}


def _file_pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "file_b": file_name(rng, used)}


def _path(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path_a": f"{bare_name(rng, used)}/{file_name(rng, used)}"}


def _path_pair(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "path_a": f"{bare_name(rng, used)}/{file_name(rng, used)}",
        "path_b": f"{bare_name(rng, used)}/{file_name(rng, used)}",
    }


def _file_ext(extension: str):
    def sample(rng: random.Random, used: set[str]) -> dict[str, str]:
        return {"file_a": file_name(rng, used, extension)}
    return sample


def _path_ext(extension: str):
    def sample(rng: random.Random, used: set[str]) -> dict[str, str]:
        return {"path_a": f"{bare_name(rng, used)}/{file_name(rng, used, extension)}"}
    return sample


def _grep(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {
        "path_a": f"{bare_name(rng, used)}/{file_name(rng, used)}",
        "pattern": rng.choice(PATTERNS),
    }


def _find(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"dir_a": bare_name(rng, used), "glob_a": rng.choice(GLOBS)}


def _cmd(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"cmd_a": bare_name(rng, used)}


def _clang(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"file_a": file_name(rng, used), "style": rng.choice(STYLES)}


def _cp_backup(rng: random.Random, used: set[str]) -> dict[str, str]:
    name = file_name(rng, used)
    return {"file_a": name, "file_b": f"{name}.bak"}


def _cp_copy(rng: random.Random, used: set[str]) -> dict[str, str]:
    name = file_name(rng, used)
    stem, dot, extension = name.rpartition(".")
    copy = f"{stem}-copy.{extension}" if dot else f"{name}-copy"
    return {"file_a": name, "file_b": copy}


def _yq_nested(rng: random.Random, used: set[str]) -> dict[str, str]:
    key = bare_name(rng, used)
    parent = bare_name(rng, used)
    return {
        "key_a": key, "parent_a": parent, "file_a": file_name(rng, used),
        "query": f".{parent}.{key}",
    }


def _yq_mapping(rng: random.Random, used: set[str]) -> dict[str, str]:
    parent = bare_name(rng, used)
    return {
        "parent_a": parent, "file_a": file_name(rng, used),
        "query": f".{parent}.tag",
    }


def _strings_path(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {"path_a": f"{bare_name(rng, used)}/{bare_name(rng, used)}"}


def _static(rng: random.Random, used: set[str]) -> dict[str, str]:
    return {}


_SAMPLERS = {
    "cat_changelog": _file,
    "cat_release": _path,
    "awk_field": _file,
    "awk_column": _path,
    "grep_regex": _grep,
    "grep_pattern": _grep,
    "find_glob": _find,
    "find_named": _find,
    "git_porcelain": _static,
    "git_log": _static,
    "uniq_colors": _file,
    "uniq_cities": _file,
    "head_license": _file,
    "head_server": _path,
    "wc_main": _path,
    "wc_events": _path,
    "zcat_access": _file_ext("gz"),
    "zcat_db": _path_ext("gz"),
    "cmp_images": _file_pair,
    "cmp_build": _path_pair,
    "diff_before": _file_pair,
    "diff_expected": _file_pair,
    "unzip_release": _file_ext("zip"),
    "unzip_artifacts": _path_ext("zip"),
    "strings_server": _strings_path,
    "strings_firmware": _file,
    "clangformat_llvm": _clang,
    "clangformat_chromium": _clang,
    "type_ll": _cmd,
    "type_printf": _cmd,
    "which_node": _cmd,
    "which_ruby": _cmd,
    "ulimit_openfiles": _static,
    "ulimit_query": _static,
    "cp_settings": _cp_backup,
    "cp_notes": _cp_copy,
    "yq_replicas": _yq_nested,
    "yq_image": _yq_mapping,
    "grep_scorer": _grep,
    "find_scorer": _find,
}


def random_records(seed: int, variants_per_family: int = 1) -> list[dict]:
    """Anchor records plus fresh name-varied variants of every record shape."""
    if type(variants_per_family) is not int or variants_per_family <= 0:
        raise ValueError("variants_per_family must be a positive integer")
    rng = random.Random(seed)
    used: set[str] = set()
    rows = anchor_records()
    for kind in KINDS:
        for _ in range(variants_per_family):
            rows.append(_record(kind, _SAMPLERS[kind](rng, used)))
    return rows
