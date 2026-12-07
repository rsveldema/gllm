"""Bounded file search and Python-script tools for the CLI."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile


IGNORED_DIRECTORIES = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", "checkpoints"}
)
MAX_SEARCH_FILES = 10_000
MAX_RESULTS = 100
MAX_OUTPUT_CHARS = 20_000
MAX_FILE_CHARS = 1_000_000
PYTHON_TIMEOUT_SECONDS = 30
GIT_TIMEOUT_SECONDS = 30
GIT_READ_ONLY_COMMANDS = {
    "status": {"--short", "-s", "--branch", "-b", "--porcelain", "--porcelain=v1"},
    "diff": {"--stat", "--name-only", "--name-status", "--cached", "--staged", "--check"},
    "log": {"--oneline", "--graph", "--decorate", "--all"},
    "show": {"--stat", "--name-only", "--oneline"},
    "branch": {"--list", "-a", "--all", "-r", "--remotes", "--show-current", "-v"},
    "ls-files": {"--cached", "--others", "--exclude-standard", "--stage", "--modified"},
}
_GIT_REFERENCE = re.compile(r"(?:HEAD(?:~[0-9]+|\^[0-9]*)?|[A-Za-z0-9][A-Za-z0-9._/-]*)")


def _raise_walk_error(error: OSError) -> None:
    raise error


def run_workspace_tool(
    name: str, arguments: dict[str, object], workspace: Path
) -> str:
    workspace = workspace.resolve()
    if name == "awk":
        _validate_arguments(arguments, {"path", "field"})
        path = _resolve_workspace_path(workspace, _string_argument(arguments, "path"))
        field = arguments["field"]
        if type(field) is not int or field < 1:
            raise ValueError("awk requires a positive field number")
        if not path.is_file() or IGNORED_DIRECTORIES.intersection(path.relative_to(workspace).parts):
            raise ValueError("awk requires a regular workspace file outside ignored directories")
        try:
            with path.open(encoding="utf-8") as stream:
                text = stream.read(MAX_FILE_CHARS + 1)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"could not read workspace file: {exc}") from exc
        if len(text) > MAX_FILE_CHARS:
            raise ValueError("awk input exceeds the file size limit")
        lines = text.split("\n")
        if not lines[-1]:
            lines.pop()
        output = "".join(
            (fields[field - 1] if field <= len(fields) else "") + "\n"
            for fields in map(str.split, lines)
        )
        if len(output) > MAX_OUTPUT_CHARS:
            return output[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
        return output
    if name == "cat":
        _validate_arguments(arguments, {"path"})
        path = _resolve_workspace_path(workspace, _string_argument(arguments, "path"))
        if not path.is_file() or IGNORED_DIRECTORIES.intersection(path.relative_to(workspace).parts):
            raise ValueError("cat requires a regular workspace file outside ignored directories")
        try:
            with path.open(encoding="utf-8", newline="") as stream:
                text = stream.read(MAX_OUTPUT_CHARS + 1)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"could not read workspace file: {exc}") from exc
        if len(text) > MAX_OUTPUT_CHARS:
            return text[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
        return text
    if name == "grep":
        _validate_arguments(arguments, {"pattern"}, {"path"})
        pattern = _string_argument(arguments, "pattern")
        path = _string_argument(arguments, "path", default=".")
        return _grep(workspace, pattern, path)
    if name == "sed":
        _validate_arguments(arguments, {"path", "old", "new"})
        path = _resolve_workspace_path(workspace, _string_argument(arguments, "path"))
        old = _string_argument(arguments, "old")
        new = arguments["new"]
        if not isinstance(new, str):
            raise ValueError("sed requires a string replacement")
        return _replace_file_text(workspace, path, old, new)
    if name == "find":
        _validate_arguments(arguments, {"name"}, {"path"})
        name_pattern = _string_argument(arguments, "name")
        path = _string_argument(arguments, "path", default=".")
        return _find(workspace, name_pattern, path)
    if name == "python":
        _validate_arguments(arguments, {"path"})
        script_path = _string_argument(arguments, "path")
        return _run_python(workspace, script_path)
    if name == "git":
        _validate_arguments(arguments, {"args"})
        git_arguments = arguments["args"]
        if not isinstance(git_arguments, list) or any(
            not isinstance(argument, str) or not argument
            for argument in git_arguments
        ):
            raise ValueError("git requires a nonempty array of argument strings")
        return _run_git(workspace, git_arguments)
    raise ValueError(f"unknown workspace tool: {name}")


def _validate_arguments(
    arguments: dict[str, object],
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    supplied = set(arguments)
    allowed = required | (optional or set())
    missing = required - supplied
    extra = supplied - allowed
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(sorted(missing))}")
        if extra:
            details.append(f"unexpected: {', '.join(sorted(extra))}")
        raise ValueError(f"invalid tool arguments ({'; '.join(details)})")


def _string_argument(
    arguments: dict[str, object], key: str, *, default: str | None = None
) -> str:
    value = arguments.get(key, default)
    if not isinstance(value, str) or not value:
        raise ValueError(f"tool argument {key!r} must be a nonempty string")
    return value


def _resolve_workspace_path(workspace: Path, value: str) -> Path:
    requested = Path(value)
    if requested.is_absolute():
        raise ValueError("tool paths must be relative to the repository root")
    resolved = (workspace / requested).resolve()
    try:
        resolved.relative_to(workspace)
    except ValueError as exc:
        raise ValueError("tool paths must stay inside the repository root") from exc
    if not resolved.exists():
        raise ValueError(f"workspace path does not exist: {value}")
    return resolved


def _iter_files(workspace: Path, base: Path) -> Iterator[Path]:
    if IGNORED_DIRECTORIES.intersection(base.relative_to(workspace).parts):
        return
    if base.is_file():
        yield base
        return
    if not base.is_dir():
        raise ValueError(f"workspace path is not a file or directory: {base}")

    visited = 0
    for current, directories, filenames in os.walk(
        base, topdown=True, onerror=_raise_walk_error
    ):
        current_path = Path(current)
        directories[:] = [
            name for name in sorted(directories)
            if name not in IGNORED_DIRECTORIES
            and not (current_path / name).is_symlink()
        ]
        for filename in sorted(filenames):
            candidate = current_path / filename
            if candidate.is_symlink():
                continue
            visited += 1
            if visited > MAX_SEARCH_FILES:
                raise ValueError(
                    f"search exceeds {MAX_SEARCH_FILES} files; narrow the path"
                )
            yield candidate


def _replace_file_text(workspace: Path, path: Path, old: str, new: str) -> str:
    relative = path.relative_to(workspace)
    if not path.is_file() or IGNORED_DIRECTORIES.intersection(relative.parts):
        raise ValueError("sed requires a regular workspace file outside ignored directories")
    temporary = None
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            original = stream.read(MAX_FILE_CHARS + 1)
            mode = os.fstat(stream.fileno()).st_mode & 0o777
        count = original.count(old)
        if max(len(original), len(original) + count * (len(new) - len(old))) > MAX_FILE_CHARS:
            raise ValueError("sed input or output exceeds the edit size limit")
        if not count or old == new:
            return f"No changes to {relative}."
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(original.replace(old, new))
            os.fchmod(stream.fileno(), mode)
        temporary.replace(path)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"could not edit {relative}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return f"Replaced {count} occurrence(s) in {relative}."


def _format_results(results: list[str], empty_message: str) -> str:
    if not results:
        return empty_message
    output = "\n".join(results)
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
    return output


def _grep(workspace: Path, pattern: str, path: str) -> str:
    try:
        expression = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"invalid grep pattern: {exc}") from exc
    base = _resolve_workspace_path(workspace, path)
    results = []
    skipped_non_utf8 = 0
    for file_path in _iter_files(workspace, base):
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            skipped_non_utf8 += 1
            continue
        relative = file_path.relative_to(workspace).as_posix()
        for line_number, line in enumerate(lines, 1):
            if expression.search(line):
                excerpt = line if len(line) <= 500 else line[:497] + "..."
                if len(results) == MAX_RESULTS:
                    results.append(f"[stopped after {MAX_RESULTS} matches]")
                    return _format_results(results, "No matches found.")
                results.append(f"{relative}:{line_number}:{excerpt}")
    if skipped_non_utf8:
        note = f"Skipped {skipped_non_utf8} non-UTF-8 file(s)."
        if not results:
            return f"No matches found. {note}"
        results.append(note)
    return _format_results(results, "No matches found.")


def _find(workspace: Path, name_pattern: str, path: str) -> str:
    base = _resolve_workspace_path(workspace, path)
    results = []
    for file_path in _iter_files(workspace, base):
        if fnmatch.fnmatchcase(file_path.name, name_pattern):
            if len(results) == MAX_RESULTS:
                results.append(f"[stopped after {MAX_RESULTS} matches]")
                return _format_results(results, "No files found.")
            results.append(file_path.relative_to(workspace).as_posix())
    return _format_results(results, "No files found.")


def _validate_git_arguments(arguments: list[str]) -> list[str]:
    if not arguments or arguments[0] not in GIT_READ_ONLY_COMMANDS:
        commands = ", ".join(sorted(GIT_READ_ONLY_COMMANDS))
        raise ValueError(f"git supports read-only commands: {commands}")

    command, *options = arguments
    allowed_options = GIT_READ_ONLY_COMMANDS[command]
    index = 0
    while index < len(options):
        option = options[index]
        if command == "status" and option == "--":
            paths = [Path(value) for value in options[index + 1:]]
            if not paths or any(path.is_absolute() or ".." in path.parts for path in paths):
                raise ValueError("git status requires repository-relative paths after --")
            return arguments
        if option in allowed_options:
            index += 1
            continue
        if command in {"log", "show"} and _GIT_REFERENCE.fullmatch(option):
            index += 1
            continue
        if command == "log" and option == "-n":
            index += 1
            if index >= len(options) or not options[index].isdecimal():
                raise ValueError("git log -n requires a positive count")
            count = int(options[index])
            if not 1 <= count <= 100:
                raise ValueError("git log count must be between 1 and 100")
            index += 1
            continue
        if command == "log" and option.startswith("--max-count="):
            count_text = option.removeprefix("--max-count=")
            if not count_text.isdecimal() or not 1 <= int(count_text) <= 100:
                raise ValueError("git log count must be between 1 and 100")
            index += 1
            continue
        raise ValueError(f"unsupported or unsafe git argument: {option}")
    return arguments


def _run_git(workspace: Path, arguments: list[str]) -> str:
    arguments = _validate_git_arguments(arguments)
    command = arguments[0]
    safe_options = []
    if command in {"diff", "show"}:
        safe_options = ["--no-ext-diff", "--no-textconv"]
    command_arguments = arguments
    if command == "log" and not any(
        argument == "-n"
        or argument.startswith("--max-count=")
        or re.fullmatch(r"-[0-9]+", argument)
        for argument in arguments[1:]
    ):
        command_arguments = [*arguments, "--max-count=20"]
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("GIT_")
    }
    environment.update({
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_LITERAL_PATHSPECS": "1",
        "GIT_PAGER": "cat",
        "GIT_TERMINAL_PROMPT": "0",
        "LC_ALL": "C",
        "PAGER": "cat",
    })
    try:
        result = subprocess.run(
            [
                "git", "--no-pager", "-C", str(workspace), "-c",
                "core.fsmonitor=false", command, *safe_options, *command_arguments[1:],
            ],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
            env=environment,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"git command timed out after {GIT_TIMEOUT_SECONDS} seconds"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not run git: {exc}") from exc

    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        message = f"git command exited with status {result.returncode}"
        if detail:
            message += f": {detail}"
        raise ValueError(message)
    output = result.stdout
    if result.stderr:
        output += ("\n" if output and not output.endswith("\n") else "")
        output += f"[stderr]\n{result.stderr}"
    if not output:
        output = "Git command completed successfully (no output)."
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
    return output.rstrip("\n")


def _run_python(workspace: Path, path: str) -> str:
    script = _resolve_workspace_path(workspace, path)
    if not script.is_file() or script.suffix != ".py":
        raise ValueError("python requires the path of a .py file in the repository")
    try:
        result = subprocess.run(
            [sys.executable, str(script)],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PYTHON_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"Python script timed out after {PYTHON_TIMEOUT_SECONDS} seconds"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not run Python script: {exc}") from exc

    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        message = f"Python script exited with status {result.returncode}"
        if detail:
            message += f": {detail}"
        raise ValueError(message)

    output = result.stdout
    if result.stderr:
        output += ("\n" if output and not output.endswith("\n") else "")
        output += f"[stderr]\n{result.stderr}"
    if not output:
        output = "Script completed successfully (no output)."
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
    return output.rstrip("\n")
