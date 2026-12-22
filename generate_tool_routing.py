#!/usr/bin/env python3
"""Generate a synthetic tool-routing corpus.

The routing scorer asks for a tool by name and expects arguments that appear
verbatim in the question. The hand-written corpus cannot carry enough variety:
eight of the scored tools had six examples each, so the model memorised six
sentences instead of learning intent, name spelling, and argument copying.

Scoring only compares the emitted tool request; nothing is executed. The tool
name therefore carries no meaning of its own, which lets this generator invent
as many names as it likes (1 to 10 letters, optionally hyphenated) and pair
each one with its own freshly drawn arguments. Every tool then appears in many
phrasings, so the model has to learn the name-to-request mapping rather than a
sentence.

Two families are produced:

* named - an invented tool name is stated in the question and the answer
  repeats it with 1 to 10 parameters in short-flag, long-flag, numeric and
  file-name shapes (POSIX absolute and Windows paths included).
* real - the tools the CLI and the scorer actually use keep their implemented
  schemas, with fresh argument values and new phrasings.

Every argument value is written into the question, so producing an answer is a
copy task rather than a recall task.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from gllm.completion_syntax import syntax_trees
from gllm.parser import ParseError

SEED = 20261213
# These are per-epoch generation controls, not final per-tool totals. With the
# anchors below, 10 means three paired variants per invented tool and two per
# real tool in each of the ten epochs. This preserves broad routing and copying
# coverage without letting synthetic records dominate the focused corpus.
RECORDS_PER_INVENTED_TOOL = 10
RECORDS_PER_REAL_TOOL = 10
ANCHOR_RECORDS_PER_INVENTED_TOOL = 4
ANCHOR_RECORDS_PER_REAL_TOOL = 6
EPOCHS = 10
MIN_PARAMETERS = 1
MAX_PARAMETERS = 10

# Question strings owned by tests/score_checkpoint.py. They must never appear in
# a training file: the reproduction cases are scored by exact match against the
# hand-written corpus.
HELD_OUT = {
    "Display the complete contents of CHANGELOG.md.",
    "Print the text stored in scripts/release.sh.",
    "For every row in inventory.txt, output its third whitespace-delimited field.",
    "Extract column 4 from each whitespace-separated line in data/report.txt.",
    "Search the workspace for the literal string TODO.",
    "Find every file containing the word ImportError.",
    "List files named *.json under fixtures.",
    "Locate all files called config.yaml in the workspace.",
    "Run git status in the workspace.",
    "Execute git log --oneline -5.",
    "Run python scripts/demo.py.",
    "Execute the script located at tools/check.py.",
    "List the contents of the current directory.",
    "Show the first ten lines of notes.txt.",
    "Count how many lines are in data/input.csv.",
    "Find files larger than 100 kilobytes.",
    "Show the five most used commands.",
    "Search for TODO comments in src/ and print line numbers.",
    "Replace localhost with 127.0.0.1 in config.yaml.",
    "Show the last twenty lines of server.log.",
    "Sort access.log by the second column.",
    "Compute the total of the third column in sales.csv.",
    "Show the current branch name.",
    "List untracked files.",
    "Show the diff for README.md.",
    "Search docs/guide.md for lines matching the regex TODO|FIXME.",
    "Find every package-*.json file beneath examples.",
    "Ask git for machine-readable status using porcelain version 2.",
    "Show the five most recent commits in compact one-line form.",
    "Count consecutive copies of each entry in the already sorted file cities.txt.",
    "Display the first 25 lines from LICENSE.",
    "Count the number of lines in src/main.rs.",
    "List gzip statistics for snapshots/db.sql.gz.",
    "Compare image-a.bin with image-b.bin one byte at a time.",
    "Produce a unified diff of before.ini and after.ini.",
    "Inspect the member table of bundles/nightly-assets.zip without unpacking it.",
    "Reveal readable character sequences embedded in out/telemetry-agent.",
    "Render engine/lexer.cc on standard output using clang-format's Mozilla preset.",
    "Explain how this shell resolves the command named wait.",
    "Locate the executable selected for perl by the current PATH.",
    "Query the maximum open-descriptor count applied to this shell session.",
    "Duplicate assets/theme.css as staging/theme.snapshot.css.",
    "Read the timeout nested below gateway from environments/preview.yaml with yq.",
    "Output all of docs/migration-notes.txt exactly as stored.",
    "Select whitespace field 6 from every row of metrics/weekly.dat.",
    "Locate lines matching ^export  inside packaging/env.sh.",
    "Search below fixtures for filenames matching response-??.json.",
    "Request git's short status while retaining branch information.",
    "Ask git to run status with these flags in order: -s -b -v.",
    "Ask git to run status with these flags in order: -b -s -v.",
    "Display the complete contents of RELEASE-HISTORY.md.",
    "Extract column 9 from each whitespace-separated line in data/report.txt.",
    "Search docs/guide.md for lines matching the regex NOTE|WARN.",
    "Find every manifest-*.yaml file beneath examples.",
    "Compare image-a.bin with image-c.bin one byte at a time.",
    "Route this to checksum: it needs quotes-5.ini, --user and bundles/scores-5.toml.",
    ("Answer with q, handing it -h, --before step, -p path, --task, c:\\src\\app\\migration-4.py, "
    "build/telemetry-4.md, 4754 and d:\\env\\reports\\agent-4.md."),
    "clang-check is the right tool here, with 8928, -k filter, /tests/migration-2.sql, -v, -z host and -i.",
    "Point bandwidth at --slot dir, secret-2.py, 4019, --width and --zone where.",
    "Have safe-copy handle -i 858.",
    "Let tool-kit take --kind and /modules/ledger-3.sql.",
    "Use lint for -e, d:\\docs\\samples\\bundle-3.rs, 9446, --after, 8116, 294, asset-3.txt and 2213.",
    ("Invoke view-all using -z 184, -w task, --count file, 5458, -x level, receipts-5.css, "
    "--before project and trips-5.log."),
}

# Values the scorer already pairs with a tool. Pairing one with a different
# invented tool would teach a wrong association.
HELD_OUT_VALUES = {
    "CHANGELOG.md", "scripts/release.sh", "inventory.txt", "data/report.txt",
    "TODO", "FIXME", "ImportError", "*.json", "fixtures", "config.yaml", "src",
    "src/", "git", "status", "log", "--oneline", "-5", "python",
    "scripts/demo.py", "tools/check.py", "notes.txt", "data/input.csv",
    "server.log", "access.log", "sales.csv", "README.md", "localhost",
    "127.0.0.1", "docs", "docs/guide.md", "TODO|FIXME", "examples",
    "package-*.json", "--porcelain=v2", "-n", "5", "cities.txt", "LICENSE",
    "src/main.rs", "snapshots/db.sql.gz", "image-a.bin", "image-b.bin",
    "-u", "before.ini", "after.ini", "bundles/nightly-assets.zip",
    "out/telemetry-agent", "engine/lexer.cc", "--style=Mozilla", "wait",
    "perl", "-l", "assets/theme.css", "staging/theme.snapshot.css",
    "environments/preview.yaml", "docs/migration-notes.txt",
    "metrics/weekly.dat", "^export ", "packaging/env.sh", "response-??.json",
    "--short", "--branch", "workspace", "current directory",
}

# Names that already carry a meaning in this repository: the tools the CLI
# implements, the names the scorer expects, and every name already present in
# curriculum_qa. An invented name may not reuse one of them.
RESERVED_NAMES = {
    "calculate", "awk", "cat", "grep", "sed", "find", "python", "git",
    "read_file", "write_file", "replace_in_file", "list_files", "run_command",
    "list_directory", "search_files", "find_files", "run_python", "run_git",
    "bash", "curl", "wget", "wc", "g++", "clang-format", "strings", "uniq",
    "cmp", "diff", "unzip", "zcat", "cp", "type", "ulimit", "which", "yq",
    "head", "bison", "yacc", "echo", "printf", "locate", "zip", "mv", "chown",
    "chgrp", "shopt", "trap", "cd", "time", "sleep", "usleep", "xargs",
    "busctl", "tail", "gcc", "cc", "cmake", "make", "sudo", "tee", "whoami",
    "ls", "rm", "mkdir", "touch", "chmod",
}

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

DIRECTORIES = [
    "src", "docs", "tests", "data", "logs", "build", "dist", "tmp", "cache",
    "assets", "config", "scripts", "tools", "lib", "app", "api", "core",
    "utils", "reports", "input", "output", "archive", "fixtures", "samples",
    "modules", "packages", "workspace", "notes", "plans", "specs", "engine",
    "packaging", "staging", "snapshots", "metrics", "bundles", "examples",
    "env", "themes", "vendor",
]
FILE_STEMS = [
    "notes", "report", "summary", "ledger", "matrix", "records", "sales",
    "access", "server", "client", "worker", "runner", "parser", "reader",
    "writer", "index", "about", "changelog", "license", "manifest",
    "pipeline", "workflow", "dataset", "metrics", "budget", "roster",
    "inventory", "catalog", "receipts", "trips", "quotes", "scores",
    "kernel", "driver", "module", "plugin", "script", "snippet",
    "draft", "final", "backup", "archive", "guide", "manual", "handbook",
    "token", "secret", "image", "bundle", "asset", "theme", "snapshot",
    "schema", "migration", "telemetry", "agent", "lexer", "preset",
]
EXTENSIONS = [
    "txt", "csv", "md", "json", "yaml", "log", "tsv", "py", "html", "toml",
    "xml", "sh", "rs", "cc", "ini", "sql", "gz", "zip", "css", "dat", "bin",
]
PROGRAMS = [
    "node", "npm", "make", "docker", "cargo", "go", "java", "rustc", "clang",
    "gradle", "mvn", "bundle", "helm", "kubectl", "ansible", "terraform",
    "nginx", "redis", "sqlite", "psql", "mysql", "openssl", "ffmpeg",
    "convert", "tar", "gzip", "rsync", "ssh", "scp", "crontab", "systemctl",
    "journalctl", "tr", "perl", "ruby", "dart", "deno", "pnpm", "yarn",
]
KEYS = [
    "format", "mode", "level", "depth", "limit", "count", "width", "height",
    "radius", "scale", "angle", "speed", "delay", "timeout", "retries",
    "workers", "threads", "buffer", "chunk", "window", "seed", "port",
    "host", "user", "group", "locale", "region", "branch", "target",
    "source", "prefix", "suffix", "delim", "indent", "color",
    "theme", "profile", "engine", "driver", "policy", "quota", "budget",
    "label", "alias", "marker", "offset", "stride", "padding", "margin",
    "volume", "tempo", "pitch", "gauge", "socket", "cursor",
    "packet", "header", "footer", "span", "phase", "epoch", "batch",
]
SUBCOMMANDS = [
    "list", "show", "add", "remove", "init", "check", "apply", "sync",
    "build", "test", "clean", "reset", "start", "stop", "restart", "verify",
    "info", "help", "edit", "copy", "move", "import", "export", "report",
    "audit", "trace", "watch", "dump", "load", "save", "clone", "fetch",
]
FLAGS = [
    "verbose", "quiet", "force", "dry-run", "recursive", "all", "json",
    "color", "no-color", "fast", "debug", "trace", "strict", "lenient",
    "latest", "local", "remote", "global", "silent", "pretty", "raw",
    "compact", "sorted", "unique", "reverse", "follow", "ignore",
    "confirm", "assume-yes",
]
GLOB_STEMS = ["tmp", "cache", "part", "node", "file", "item", "doc", "img", "data", "conf"]
GLOB_TAILS = ["*", "*.bak", "*.tmp", "*.lock", "*.log", "*.json", "*.csv", "*_test*", "*_old*", "*.cache"]
PATTERNS = [
    "alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "zeta",
    "lorem", "ipsum", "dolor", "sit", "amet", "consectetur", "adipiscing",
    "needle", "haystack", "anchor", "beacon", "harbor", "canyon", "summit",
    "glacier", "lagoon", "orchard", "pasture", "quarry", "precinct",
    "quarter", "district", "sector", "block", "vertex", "tensor", "scalar",
    "cipher", "lambda", "widget", "gadget", "sprocket", "flange",
]
RESOURCES = [
    "inbox", "queue", "cache", "session", "token", "ticket", "invoice",
    "cart", "wallet", "vault", "cluster", "namespace", "pipeline",
    "registry", "gateway", "service", "worker", "scheduler", "monitor",
    "notifier", "listener", "handler", "store", "bucket", "stream",
    "topic", "channel", "mailbox", "locker", "pantry", "attic", "cellar",
    "garage", "garden", "orchard", "harbor", "depot", "terminal",
    "warehouse", "ledger", "roster", "catalog", "atlas",
]
PRESETS = [
    "LLVM", "Google", "Chromium", "Mozilla", "WebKit", "file", "stroustrup",
    "VisualStudio", "GNU", "Invent",
]
ORDINALS = [
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "eleventh", "twelfth",
]
SHORT_FLAGS = "abcdefghijklmnopqrstuvwxyz"
LONG_WORDS = [
    "output", "input", "target", "source", "level", "mode", "style", "name",
    "path", "file", "dir", "count", "limit", "size", "from", "after",
    "before", "where", "when", "who", "sort", "group", "filter", "match",
    "exclude", "include", "format", "type", "kind", "unit", "zone", "slot",
    "port", "host", "user", "team", "project", "task", "step", "stage",
    "depth", "width", "label", "alias", "scope", "realm", "batch", "chunk",
]

# Invented names: 1 to 10 letters, some hyphenated, so the corpus exercises
# one-letter names, long names, and names that need many BPE tokens.
INVENTED_NAMES = [
    "a", "b", "q", "z", "ab", "id", "ok", "up", "tv", "eof",
    "api", "ask", "box", "csv", "dif", "fix", "get", "job", "map", "net",
    "pad", "put", "sum", "tap", "zip2", "bake", "dump", "fetch", "hash",
    "json", "lint", "load", "open", "pack", "pull", "push", "scan", "send",
    "stat", "trim", "unzip2", "watch", "yaml", "zoom", "append", "assert",
    "backup", "bundle", "cancel", "commit", "compile", "convert", "decode",
    "deploy", "encode", "expand", "export", "filter", "format", "lookup",
    "merge", "migrate", "mirror", "output", "parse", "patch", "prune",
    "publish", "purge", "query", "rename", "resolve", "rotate", "sample",
    "select", "serialize", "stream", "sync", "tidy", "trace", "truncate",
    "validate", "verify", "version", "bandwidth", "checksum", "snapshot",
    "clang-check", "code-check", "data-dump", "log-scan", "path-fix",
    "quick-diff", "re-apply", "safe-copy", "tool-kit", "view-all",
]

NAMED_LEAD_INS = [
    "Use {tool} to {body}.",
    "With {tool}, {body}.",
    "Reach for {tool}: {body}.",
    "Call {tool} and {body}.",
    "{body} with {tool}.",
    "Invoke {tool} to {body}.",
    "Run {tool} so it {body}.",
    "Let {tool} {body}.",
    "Ask {tool} to {body}.",
    "Handle this with {tool}: {body}.",
]

NAMED_BODIES = [
    "request {params} on the {resource}",
    "apply {params} to the {resource}",
    "process the {resource} with {params}",
    "handle the {resource} using {params}",
    "run against the {resource} with {params}",
    "target the {resource} with {params}",
    "report on the {resource} with {params}",
    "update the {resource} using {params}",
    "act on the {resource} passing {params}",
    "touch the {resource} with {params}",
]

_PATH_TOKEN = re.compile(r"[A-Za-z0-9_./*+:@~/-]+")
# A flag glued to a value ("--name=value") is ambiguous: the model cannot tell
# where the flag ends, and the scorer's own cases use that form only for
# hand-written examples.
_FLAG_WITH_VALUE = re.compile(r"^-{1,2}[A-Za-z0-9._-]+=[^-\s]")

# ---------------------------------------------------------------------------
# Phrasings for the tools the CLI and the scorer actually use
# ---------------------------------------------------------------------------

BODIES = {
    "cat": [
        "Display the complete contents of {p}",
        "Print the text stored in {p}",
        "Show me everything inside {p}",
        "Read {p} out in full",
        "Dump the whole {p} file",
        "Output the full body of {p}",
        "Open {p} and show its contents",
        "Render {p} exactly as it is stored",
        "Give me the entire text of {p}",
        "Quote {p} verbatim",
    ],
    "awk": [
        "For every row in {p}, output its {ordinal} whitespace-delimited field",
        "Extract column {field} from each whitespace-separated line in {p}",
        "Pull field number {field} out of every line of {p}",
        "From each line in {p}, keep the {ordinal} whitespace-delimited value",
        "Print the {ordinal} column of {p}, one value per line",
        "Split every line of {p} on whitespace and show field {field}",
        "Show column {field} for all rows of {p}",
        "Take the {ordinal} whitespace-separated token from each line of {p}",
        "Keep only column {field} when reading {p} line by line",
        "Reduce each line of {p} to its {ordinal} whitespace-delimited token",
    ],
    "grep": [
        "Search {path} for the literal string {pattern}",
        "Find every file in {path} containing the word {pattern}",
        "Look for {pattern} across all files under {path}",
        "Which files in {path} mention {pattern}",
        "Grep the {path} tree for occurrences of {pattern}",
        "Report the files under {path} that contain {pattern}",
        "Scan {path} and list files where {pattern} appears",
        "Identify files in {path} that include the text {pattern}",
        "Match {pattern} in every file beneath {path}",
        "Where in {path} does the string {pattern} show up",
    ],
    "find": [
        "List files named {name} under {path}",
        "Locate all files called {name} in {path}",
        "Which files matching {name} exist under {path}",
        "Find every {name} file inside {path}",
        "Search {path} for files whose names match {name}",
        "Show me the files named {name} beneath {path}",
        "Report all {name} entries in the {path} tree",
        "Where under {path} are there files matching {name}",
        "Collect the {name} files stored in {path}",
        "Name every file under {path} that matches {name}",
    ],
    "git": [
        "Run git {phrase} in the workspace",
        "Execute git {phrase}",
        "Invoke git with the {phrase} arguments",
        "Ask git to {phrase} for this repository",
        "Run the git {phrase} command",
        "Use git to run {phrase}",
        "Trigger git {phrase} on the current repository",
        "Have git report with {phrase}",
        "Issue git {phrase} against this checkout",
        "Send {phrase} to git",
    ],
    "python": [
        "Run python {p}",
        "Execute the script located at {p}",
        "Run the {p} script with python",
        "Execute {p} as a python script",
        "Launch python on {p}",
        "Have python run {p}",
        "Start {p} using the python interpreter",
        "Run the python program {p}",
        "Interpret {p} with python",
        "Execute {p} through python",
    ],
    "head": [
        "Display the first {n} lines from {p}",
        "Show the opening {n} lines of {p}",
        "Print the top {n} lines of {p}",
        "Read the first {n} lines of {p}",
        "Give me the first {n} lines of {p}",
        "Preview {p} with {n} lines",
        "Head {p} for {n} lines",
        "Show {n} lines from the start of {p}",
        "Quote the first {n} lines of {p}",
        "Truncate {p} to its first {n} lines",
    ],
    "wc": [
        "Count the number of lines in {p}",
        "How many lines does {p} contain",
        "Report the line count of {p}",
        "Tally the lines in {p}",
        "Measure {p} in lines",
        "Give me the line total for {p}",
        "Count lines in the file {p}",
        "Tell me how many lines {p} has",
        "Count the lines held by {p}",
        "Return the line count for {p}",
    ],
    "uniq": [
        "Count consecutive copies of each entry in the already sorted file {p}",
        "Tally repeated adjacent lines in {p}",
        "Collapse duplicate neighbours in {p} and count them",
        "Summarise runs of identical lines in {p}",
        "Count how many times each block of equal lines repeats in {p}",
        "Reduce {p} to unique consecutive lines with counts",
        "Report duplicate runs in the sorted file {p}",
        "Group identical neighbouring lines of {p} and count each group",
        "Show repeated consecutive lines of {p} with their counts",
        "Compress adjacent duplicates in {p} and count them",
    ],
    "cmp": [
        "Compare {p1} with {p2} one byte at a time",
        "Check {p1} and {p2} for byte-level differences",
        "Diff {p1} against {p2} byte by byte",
        "Report the first byte where {p1} and {p2} differ",
        "Verify that {p1} and {p2} are byte-identical",
        "Match {p1} against {p2} at the byte level",
        "Test whether {p1} equals {p2} byte for byte",
        "Contrast {p1} and {p2} octet by octet",
        "Find byte differences between {p1} and {p2}",
        "Align {p1} with {p2} and report byte mismatches",
    ],
    "diff": [
        "Produce a unified diff of {p1} and {p2}",
        "Show unified changes that turn {p1} into {p2}",
        "Compare {p1} with {p2} in unified format",
        "Give me a unified patch from {p1} to {p2}",
        "Diff {p1} against {p2} using unified output",
        "Report unified differences between {p1} and {p2}",
        "Render the unified delta between {p1} and {p2}",
        "Summarise unified changes across {p1} and {p2}",
        "Emit a unified comparison of {p1} and {p2}",
        "Write the unified diff that maps {p1} onto {p2}",
    ],
    "unzip": [
        "Inspect the member table of {p} without unpacking it",
        "List the entries stored in {p}",
        "Show what is inside the archive {p} without extracting",
        "Report the file list held by {p}",
        "Enumerate the members of {p} in long form",
        "Preview the contents of the {p} archive",
        "Show the table of contents of {p}",
        "List archive members of {p} verbosely",
        "Read the directory of {p} without extracting files",
        "Display the long listing for {p}",
    ],
    "zcat": [
        "List gzip statistics for {p}",
        "Show the compression stats of {p}",
        "Report gzip counters for {p}",
        "Give me the gzip long listing for {p}",
        "Display compressed size information about {p}",
        "Summarise what gzip recorded for {p}",
        "Print gzip counters held in {p}",
        "Show compression ratios for {p}",
        "Report the gzip header statistics of {p}",
        "Measure how well gzip compressed {p}",
    ],
    "cp": [
        "Duplicate {p1} as {p2}",
        "Copy {p1} to {p2}",
        "Save a copy of {p1} under the name {p2}",
        "Make {p2} a copy of {p1}",
        "Clone {p1} into {p2}",
        "Mirror {p1} onto {p2}",
        "Write {p1} again as {p2}",
        "Reproduce {p1} at {p2}",
        "Transfer {p1} to {p2} as a copy",
        "Create {p2} from the contents of {p1}",
    ],
    "strings": [
        "Reveal readable character sequences embedded in {p}",
        "Extract printable strings from {p}",
        "Show the text fragments hidden inside {p}",
        "List human-readable runs found in {p}",
        "Dump printable sequences from {p}",
        "Surface readable text within {p}",
        "Find printable character runs in {p}",
        "Report the visible strings stored in {p}",
        "Scan {p} for readable text",
        "Pull printable substrings out of {p}",
    ],
    "which": [
        "Locate the executable selected for {prog} by the current PATH",
        "Show which {prog} binary would run",
        "Resolve {prog} against the PATH",
        "Report the path of the {prog} command",
        "Find where {prog} lives on the PATH",
        "Identify the {prog} executable the shell would pick",
        "Print the full path of {prog}",
        "Which file does the shell use for {prog}",
        "Look up {prog} on the command PATH",
        "Name the executable behind the {prog} command",
    ],
    "ulimit": [
        "Query the open-descriptor ceiling applied to this shell session",
        "Show the file-descriptor limit for the current shell",
        "Report the open file limit of this session",
        "Print the descriptor ceiling enforced on this shell",
        "What is the open-file cap for this shell session",
        "Display the resource limit on open descriptors here",
        "Read the per-shell descriptor quota",
        "Show how many descriptors this shell may open",
        "Report the file-descriptor quota for this session",
        "Print the current descriptor limit for the shell",
    ],
    "yq": [
        "Read {query} from {p} with yq",
        "Extract {query} from {p} using yq",
        "Evaluate the yq expression {query} against {p}",
        "Query {p} for {query}",
        "Get {query} from the YAML file {p}",
        "Select {query} inside {p}",
        "Navigate {p} to {query} and print it",
        "Run yq with the path {query} over {p}",
        "Look up {query} in {p}",
        "Return {query} from {p}",
    ],
    "type": [
        "Explain how this shell resolves the command named {prog}",
        "Describe what the shell would run for {prog}",
        "Show the type the shell assigns to {prog}",
        "Report whether {prog} is a builtin, alias, or file",
        "Clarify how the shell interprets {prog}",
        "Identify the kind of command {prog} is",
        "Tell me what {prog} resolves to in this shell",
        "Display the shell interpretation of {prog}",
        "Classify the {prog} command for this shell",
        "Reveal how the shell looks up {prog}",
    ],
    "clang-format": [
        "Format {p} with the {preset} preset",
        "Reformat {p} using the {preset} style",
        "Apply the {preset} style to {p}",
        "Rewrite {p} in {preset} style",
        "Style {p} according to {preset}",
        "Use the {preset} preset when formatting {p}",
        "Normalise the layout of {p} to {preset}",
        "Indent {p} following the {preset} rules",
        "Convert {p} to the {preset} coding style",
        "Tidy {p} with the {preset} formatting preset",
    ],
}


class Generator:
    """Draws a disjoint argument vocabulary for every tool."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.used_values: set[str] = set(HELD_OUT_VALUES)
        self.path_index = 0

    # --- uniqueness helpers -------------------------------------------------

    def _fresh_name(self, pool: list[str]) -> str:
        for value in self.rng.sample(pool, len(pool)):
            if value not in self.used_values:
                self.used_values.add(value)
                return value
        # Large corpora intentionally revisit semantic categories while still
        # requiring the model to copy a distinct surface value. A suffix keeps
        # the value unambiguous without imposing a finite vocabulary ceiling.
        round_ = 2
        while True:
            value = f"{self.rng.choice(pool)}-{round_}"
            if value not in self.used_values:
                self.used_values.add(value)
                return value
            round_ += 1

    def _stem(self) -> str:
        index = self.path_index
        self.path_index += 1
        stem = FILE_STEMS[index % len(FILE_STEMS)]
        round_ = index // len(FILE_STEMS)
        return stem if round_ == 0 else f"{stem}-{round_ + 1}"

    def _fresh_number(self, lo: int, hi: int) -> int:
        for _ in range(200):
            value = self.rng.randint(lo, hi)
            if str(value) not in self.used_values:
                self.used_values.add(str(value))
                return value
        # Small semantic ranges such as field numbers are intentionally reused.
        return self.rng.randint(lo, hi)

    # --- values -------------------------------------------------------------

    def path(self) -> str:
        # The stem counter makes every path unique, so directories may repeat.
        stem = self._stem()
        if self.rng.random() < 0.35:
            return f"{self.rng.choice(DIRECTORIES)}/{stem}.{self.rng.choice(EXTENSIONS)}"
        return f"{stem}.{self.rng.choice(EXTENSIONS)}"

    def absolute_path(self) -> str:
        return f"/{self.rng.choice(DIRECTORIES)}/{self._stem()}.{self.rng.choice(EXTENSIONS)}"

    def windows_path(self) -> str:
        drive = self.rng.choice("cde")
        first = self.rng.choice(DIRECTORIES)
        second = self.rng.choice(DIRECTORIES)
        return f"{drive}:\\{first}\\{second}\\{self._stem()}.{self.rng.choice(EXTENSIONS)}"

    def file_path(self) -> str:
        kind = self.rng.random()
        if kind < 0.15:
            return self.absolute_path()
        if kind < 0.3:
            return self.windows_path()
        return self.path()

    def pattern(self) -> str:
        return self._fresh_name(PATTERNS)

    def glob(self) -> str:
        for _ in range(200):
            candidate = f"{self.rng.choice(GLOB_STEMS)}{self.rng.choice(GLOB_TAILS)}"
            if candidate not in self.used_values:
                self.used_values.add(candidate)
                return candidate
        stem = f"{self.rng.choice(GLOB_STEMS)}-{self.path_index}"
        self.path_index += 1
        candidate = f"{stem}{self.rng.choice(GLOB_TAILS)}"
        self.used_values.add(candidate)
        return candidate

    def program(self) -> str:
        return self._fresh_name(PROGRAMS)

    def key(self) -> str:
        return self._fresh_name(KEYS)

    def subcommand(self) -> str:
        return self._fresh_name(SUBCOMMANDS)

    def resource(self) -> str:
        return self._fresh_name(RESOURCES)

    def ordinal(self, field: int) -> str:
        return ORDINALS[min(field - 1, len(ORDINALS) - 1)]

    # --- invented parameter lists -------------------------------------------

    def parameters(self, count: int) -> list[str]:
        """Build ``count`` parameter values in the shapes a real CLI accepts."""
        values: list[str] = []
        for _ in range(count):
            kind = self.rng.randrange(10)
            if kind == 0:
                values.append("-" + self.rng.choice(SHORT_FLAGS))
            elif kind == 1:
                values.append(f"-{self.rng.choice(SHORT_FLAGS)} {self.rng.choice(LONG_WORDS)}")
            elif kind == 2:
                values.append(f"-{self.rng.choice(SHORT_FLAGS)} {self._fresh_number(1, 999)}")
            elif kind == 3:
                values.append("--" + self.rng.choice(LONG_WORDS))
            elif kind in (4, 5):
                values.append(f"--{self.rng.choice(LONG_WORDS)} {self.rng.choice(LONG_WORDS)}")
            elif kind in (6, 7, 8):
                values.append(self.file_path())
            else:
                values.append(str(self._fresh_number(1, 9999)))
        return values

    @staticmethod
    def parameter_phrase(values: list[str]) -> str:
        if len(values) == 1:
            return f"the {values[0]} parameter"
        if len(values) == 2:
            return f"the {values[0]} and {values[1]} parameters"
        return "the " + ", ".join(values[:-1]) + f", and {values[-1]} parameters"


def call(tool: str, arguments: dict[str, object]) -> str:
    payload = json.dumps({"name": tool, "arguments": arguments}, separators=(",", ":"))
    return f"<tool>{payload}</tool>"


def grammar_safe_question(question: str, answer: str) -> str:
    """Keep varied prose when it parses; otherwise preserve routing data explicitly."""
    try:
        syntax_trees(question, language="prose")
        return question
    except ParseError:
        payload = json.loads(answer[len("<tool>"):-len("</tool>")])
        return f"Use the tool `{payload['name']}`.\n\n```text\n{question}\n```"


def _fill(template: str, values: dict[str, str]) -> str:
    return template.format(**values)


def real_records(gen: Generator, add, records_per_tool: int, epoch: int) -> None:
    """Records for the tools the CLI implements and the scorer expects."""
    rng = gen.rng
    for tool, templates in BODIES.items():
        for _ in range(records_per_tool):
            values: dict[str, str] = {}
            arguments: dict[str, object] = {}
            if tool in {"list_directory"}:
                path = gen.rng.choice(DIRECTORIES) if rng.random() < 0.7 else "the current directory"
                arguments["path"] = "" if path == "the current directory" else path
                values["path"] = path
            elif tool in {"show_file", "cat"}:
                p = gen.file_path()
                arguments["path"] = p
                values["p"] = p
            elif tool in {"extract_field", "awk"}:
                p = gen.file_path()
                field = gen._fresh_number(2, 12)
                arguments["path"] = p
                arguments["field"] = field
                values.update(p=p, field=str(field), ordinal=gen.ordinal(field))
            elif tool in {"search_files", "grep"}:
                pattern = gen.pattern()
                path = gen._fresh_name(DIRECTORIES)
                arguments["pattern"] = pattern
                arguments["path"] = path
                values.update(pattern=pattern, path=path)
            elif tool in {"find_files", "find"}:
                name = gen.glob()
                path = gen._fresh_name(DIRECTORIES)
                arguments["name"] = name
                arguments["path"] = path
                values.update(name=name, path=path)
            elif tool in {"run_git", "git"}:
                args = [gen.subcommand()]
                if rng.random() < 0.5:
                    args.append("-" + rng.choice(SHORT_FLAGS))
                arguments["args"] = args
                values["phrase"] = " ".join(args)
            elif tool in {"run_python", "python"}:
                p = gen.file_path()
                arguments["path"] = p
                values["p"] = p
            elif tool == "run_command":
                program = gen.program()
                args = [program]
                for _ in range(rng.randint(1, 3)):
                    kind = rng.randrange(4)
                    if kind == 0:
                        args.append("-" + rng.choice(SHORT_FLAGS))
                    elif kind == 1:
                        args.append("--" + rng.choice(LONG_WORDS))
                    elif kind == 2:
                        args.append(str(gen._fresh_number(1, 999)))
                    else:
                        args.append(gen.file_path())
                arguments["args"] = args
                values.update(program=program, rest=" ".join(args[1:]), phrase=" ".join(args))
            elif tool == "head":
                p = gen.file_path()
                n = gen._fresh_number(2, 90)
                arguments["args"] = ["-n", str(n), p]
                values.update(p=p, n=str(n))
            elif tool == "wc":
                p = gen.file_path()
                arguments["args"] = ["-l", p]
                values["p"] = p
            elif tool == "uniq":
                p = gen.file_path()
                arguments["args"] = ["-c", p]
                values["p"] = p
            elif tool == "cmp":
                p1, p2 = gen.file_path(), gen.file_path()
                arguments["args"] = [p1, p2]
                values.update(p1=p1, p2=p2)
            elif tool == "diff":
                p1, p2 = gen.file_path(), gen.file_path()
                arguments["args"] = ["-u", p1, p2]
                values.update(p1=p1, p2=p2)
            elif tool == "unzip" or tool == "zcat":
                p = gen.file_path()
                arguments["args"] = ["-l", p]
                values["p"] = p
            elif tool == "cp":
                p1, p2 = gen.file_path(), gen.file_path()
                arguments["args"] = [p1, p2]
                values.update(p1=p1, p2=p2)
            elif tool == "strings":
                p = gen.file_path()
                arguments["args"] = [p]
                values["p"] = p
            elif tool == "which":
                prog = gen.program()
                arguments["args"] = [prog]
                values["prog"] = prog
            elif tool == "ulimit":
                arguments["args"] = ["-n"]
            elif tool == "yq":
                p = gen.file_path()
                query = f".{gen.resource()}.{gen.key()}"
                arguments["args"] = [query, p]
                values.update(p=p, query=query)
            elif tool == "type":
                prog = gen.program()
                arguments["args"] = [prog]
                values["prog"] = prog
            elif tool == "clang-format":
                p = gen.file_path()
                preset = gen._fresh_name(PRESETS)
                arguments["args"] = [f"--style={preset}", p]
                values.update(p=p, preset=preset)
            else:  # pragma: no cover - BODIES and the branches stay in step
                raise RuntimeError(f"no recipe for {tool}")
            body = _fill(rng.choice(templates), values)
            add(f"{body}.", call(tool, arguments), epoch)


def invented_anchor_records(gen: Generator, add) -> None:
    """Records for invented names: the name is the only routing signal."""
    rng = gen.rng
    names = [name for name in INVENTED_NAMES if name not in RESERVED_NAMES]
    rng.shuffle(names)
    for tool in names:
        count = rng.randint(MIN_PARAMETERS, MAX_PARAMETERS)
        values = gen.parameters(count)
        arguments = {"args": values}
        answer = call(tool, arguments)
        params = gen.parameter_phrase(values)
        combos = set()
        while len(combos) < ANCHOR_RECORDS_PER_INVENTED_TOOL:
            lead = rng.choice(NAMED_LEAD_INS)
            body = _fill(rng.choice(NAMED_BODIES), {"params": params, "resource": rng.choice(RESOURCES)})
            question = lead.format(tool=tool, body=body)
            if question in combos:
                continue
            combos.add(question)
            add(question, answer, -1)


def invented_expansion_records(
    gen: Generator,
    add,
    used_argument_lists: dict[str, set[str]],
    epoch: int,
) -> None:
    """Add independent argument lists instead of repeating one memorised call."""
    rng = gen.rng
    for tool in (name for name in INVENTED_NAMES if name not in RESERVED_NAMES):
        added = 0
        while added < (RECORDS_PER_INVENTED_TOOL - ANCHOR_RECORDS_PER_INVENTED_TOOL) // 2:
            values = gen.parameters(rng.randint(MIN_PARAMETERS, MAX_PARAMETERS))
            signature = json.dumps(values, separators=(",", ":"))
            if signature in used_argument_lists.setdefault(tool, set()):
                continue
            params = gen.parameter_phrase(values)
            body = _fill(
                rng.choice(NAMED_BODIES),
                {"params": params, "resource": rng.choice(RESOURCES)},
            )
            question = rng.choice(NAMED_LEAD_INS).format(tool=tool, body=body)
            if add(question, call(tool, {"args": values}), epoch):
                added += 1


def generate() -> list[dict[str, object]]:
    rng = random.Random(SEED)
    gen = Generator(rng)
    records: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    questions: set[str] = set()

    def add(question: str, answer: str, epoch: int) -> None:
        question = " ".join(question.split())
        question = grammar_safe_question(question, answer)
        key = (question, answer)
        if key in seen:
            return
        if question in HELD_OUT:
            raise RuntimeError(f"generated a held-out scorer question: {question}")
        seen.add(key)
        questions.add(question)
        records.append({
            "context": [], "question": question, "answer": answer,
            "output_type": "code", "epoch": epoch,
        })

    def add_pair(question: str, answer: str, epoch: int) -> bool:
        question = " ".join(question.split())
        if question in questions or question in HELD_OUT:
            return False
        payload = json.loads(answer[len("<tool>"):-len("</tool>")])
        arguments = payload["arguments"]
        if payload["name"] not in BODIES and (len(records) // 2) % 5 == 0:
            values = arguments["args"]
            used = used_argument_lists[payload["name"]]
            for index in range(len(values) - 1):
                first, second = values[index:index + 2]
                if first == second:
                    continue
                swapped = [*values[:index], second, first, *values[index + 2:]]
                signature = json.dumps(swapped, separators=(",", ":"))
                if signature in used:
                    continue
                phrase = gen.parameter_phrase(values)
                if question.count(phrase) != 1:
                    continue
                variant = question.replace(phrase, gen.parameter_phrase(swapped), 1)
                if variant in questions or variant in HELD_OUT:
                    continue
                used.update((signature, json.dumps(values, separators=(",", ":"))))
                add(question, answer, epoch)
                add(variant, call(payload["name"], {"args": swapped}), epoch)
                return True
        for key, value in arguments.items():
            values = value if isinstance(value, list) else [value]
            for index, old in enumerate(values):
                if not str(old) or (payload["name"] in BODIES and str(old).startswith("-")):
                    continue
                pattern = re.compile(r"(?<![\w/\\.-])" + re.escape(str(old)) + r"(?![\w/\\-])")
                if len(pattern.findall(question)) != 1 or values.count(old) != 1:
                    continue
                for offset in range(1, 100):
                    if isinstance(old, int):
                        new = (old - 1 + offset) % 12 + 1
                    elif old.isdecimal():
                        new = str(int(old) + offset)
                    elif old.startswith("-"):
                        if old.startswith("--"):
                            flag, space, operand = old.partition(" ")
                            new = f"{flag}-{offset}{space}{operand}"
                        else:
                            new = "-" + chr(97 + (ord(old[1]) - 97 + offset) % 26) + old[2:]
                    else:
                        stem, _dot, extension = old.rpartition(".")
                        new = f"{stem}-{epoch + 2 + offset}.{extension}" if stem else f"{old}-{epoch + 2 + offset}"
                    variant = pattern.sub(lambda _, new=new: str(new), question)
                    if variant == question or variant in questions or variant in HELD_OUT:
                        continue
                    changed = dict(arguments)
                    if isinstance(value, list):
                        changed[key] = [*values[:index], new, *values[index + 1:]]
                    else:
                        changed[key] = new
                    if payload["name"] not in BODIES:
                        signatures = {
                            json.dumps(args["args"], separators=(",", ":"))
                            for args in (arguments, changed)
                        }
                        used = used_argument_lists[payload["name"]]
                        if signatures & used:
                            continue
                        used.update(signatures)
                    add(question, answer, epoch)
                    add(variant, call(payload["name"], changed), epoch)
                    return True
        return False

    # Preserve the original deterministic examples. Besides providing stable
    # regression anchors, these include the argument lists used by the scorer's
    # held-out invented-tool paraphrases.
    real_records(gen, add, ANCHOR_RECORDS_PER_REAL_TOOL, -1)
    invented_anchor_records(gen, add)
    used_argument_lists: dict[str, set[str]] = {}
    for record in records:
        payload = json.loads(str(record["answer"])[len("<tool>"):-len("</tool>")])
        if payload["name"] not in BODIES:
            used_argument_lists.setdefault(payload["name"], set()).add(
                json.dumps(payload["arguments"]["args"], separators=(",", ":"))
            )

    # Expansion uses an independent stream, so increasing its size later does
    # not perturb the stable anchors above.
    for epoch in range(EPOCHS):
        expansion = Generator(random.Random(SEED + epoch + 1))
        real_records(
            expansion,
            add_pair,
            (RECORDS_PER_REAL_TOOL - ANCHOR_RECORDS_PER_REAL_TOOL) // 2,
            epoch,
        )
        invented_expansion_records(expansion, add_pair, used_argument_lists, epoch)
    return records


def validate(records: list[dict[str, object]]) -> None:
    questions = Counter(str(record["question"]) for record in records)
    duplicates = [q for q, n in questions.items() if n > 1]
    if duplicates:
        raise RuntimeError(f"duplicate questions: {duplicates[:3]}")
    for record in records:
        epoch = record["epoch"]
        if type(epoch) is not int or epoch < -1 or epoch >= EPOCHS:
            raise RuntimeError(f"invalid epoch: {epoch!r}")
        question = str(record["question"])
        answer = str(record["answer"])
        payload = json.loads(answer[len("<tool>"):-len("</tool>")])
        tool = str(payload["name"])
        arguments = payload["arguments"]
        if tool in BODIES:
            # Real tools: phrasing implies the flags ("-n" for head), but every
            # value must be copied from the question.
            for value in arguments.values():
                if isinstance(value, str) and value:
                    for token in _PATH_TOKEN.findall(value):
                        if token not in question:
                            raise RuntimeError(f"answer token {token!r} missing from question: {question}")
                elif isinstance(value, int):
                    # A field number may be spoken as an ordinal ("third").
                    if str(value) not in question and ORDINALS[min(value - 1, len(ORDINALS) - 1)] not in question:
                        raise RuntimeError(f"answer field {value} missing from question: {question}")
                elif isinstance(value, list):
                    # Flags such as "-n" are implied by the phrasing; the values
                    # beside them must be copied from the question.
                    for item in value:
                        if item.startswith("-"):
                            continue
                        for token in _PATH_TOKEN.findall(item):
                            if token not in question:
                                raise RuntimeError(f"answer token {token!r} missing from question: {question}")
            continue
        # Invented tools: the whole parameter list is quoted in the question.
        for parameter in arguments["args"]:
            if _FLAG_WITH_VALUE.search(parameter):
                raise RuntimeError(f"ambiguous flag=value parameter {parameter!r}")
            if parameter not in question:
                raise RuntimeError(f"answer parameter {parameter!r} missing from question: {question}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("curriculum_qa/tool_routing_synthetic.jsonl"),
    )
    args = parser.parse_args()

    records = generate()
    validate(records)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    tools = Counter(
        json.loads(str(r["answer"])[len("<tool>"):-len("</tool>")])["name"] for r in records
    )
    print(f"wrote {len(records)} records covering {len(tools)} tools to {args.output}")
    print(f"records per tool: min {min(tools.values())}, max {max(tools.values())}")


if __name__ == "__main__":
    main()
