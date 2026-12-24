"""Workspace tools: bounded file search, Python scripts, and approved commands."""

from __future__ import annotations

import ast
import fnmatch
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from gllm.tool_call import ToolReply

IGNORED_DIRECTORIES = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", "checkpoints"}
)
MAX_SEARCH_FILES = 10_000
MAX_RESULTS = 100
MAX_OUTPUT_CHARS = 20_000
MAX_FILE_CHARS = 1_000_000
PYTHON_TIMEOUT_SECONDS = 30
GIT_TIMEOUT_SECONDS = 30
COMMAND_TIMEOUT_SECONDS = 30
WIKIPEDIA_TIMEOUT_SECONDS = 15
MAX_WIKIPEDIA_EXTRACT_CHARS = 8_000
_PROGRAM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_WORD_QUERY = re.compile(r"[A-Za-z0-9]+")
_QUERY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "for", "from", "in", "is", "of", "on", "the",
    "to", "was", "what", "when", "where", "which", "who", "why",
})


def _raise_walk_error(error: OSError) -> None:
    raise error


def run_workspace_tool(
    name: str, arguments: dict[str, object], workspace: Path
) -> ToolReply:
    workspace = workspace.resolve()
    if name == "calculate":
        _validate_arguments(arguments, {"expression"})
        return _text_reply(_calculate(_string_argument(arguments, "expression")))
    if name == "wikipedia":
        _validate_arguments(arguments, {"query"})
        return _wikipedia(_string_argument(arguments, "query"))
    if name == "local_database":
        _validate_arguments(arguments, {"query"})
        return _local_database(workspace, _string_argument(arguments, "query"))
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
        return _text_reply(output)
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
        return _text_reply(text)
    if name == "grep":
        _validate_arguments(arguments, {"pattern"}, {"path"})
        pattern = _string_argument(arguments, "pattern")
        path = _string_argument(arguments, "path", default=".")
        return _text_reply(_grep(workspace, pattern, path))
    if name == "sed":
        _validate_arguments(arguments, {"path", "old", "new"})
        path = _resolve_workspace_path(workspace, _string_argument(arguments, "path"))
        old = _string_argument(arguments, "old")
        new = arguments["new"]
        if not isinstance(new, str):
            raise ValueError("sed requires a string replacement")
        return _text_reply(_replace_file_text(workspace, path, old, new))
    if name == "find":
        _validate_arguments(arguments, {"name"}, {"path"})
        name_pattern = _string_argument(arguments, "name")
        path = _string_argument(arguments, "path", default=".")
        return _text_reply(_find(workspace, name_pattern, path))
    if name == "python":
        _validate_arguments(arguments, {"path"})
        script_path = _string_argument(arguments, "path")
        return _run_python(workspace, script_path)
    if name == "run":
        _validate_arguments(arguments, {"code"})
        return _run_python_source(workspace, _string_argument(arguments, "code"))
    if name == "git":
        _validate_arguments(arguments, {"args"})
        git_arguments = arguments["args"]
        if not isinstance(git_arguments, list) or any(
            not isinstance(argument, str) or not argument
            for argument in git_arguments
        ):
            raise ValueError("git requires a nonempty array of argument strings")
        return _run_git(workspace, git_arguments)
    return _run_command(workspace, name, arguments)


class _PiTerm:
    """A symbolic multiple of pi, such as 6 * pi."""

    def __init__(self, coefficient: int | float) -> None:
        self.coefficient = coefficient


def _calculate(expression: str) -> str:
    """Evaluate bounded literal expressions without code execution; pi stays symbolic."""
    if len(expression) > 256:
        raise ValueError("calculate expression exceeds 256 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("calculate requires a valid arithmetic expression") from exc

    operations = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.Mod: lambda left, right: left % right,
    }
    max_sequence = 256

    def evaluate_pi(operator: ast.operator, left: object, right: object) -> _PiTerm:
        """Combine symbolic pi terms with numbers or other pi terms."""
        left_pi = isinstance(left, _PiTerm)
        right_pi = isinstance(right, _PiTerm)
        if isinstance(operator, ast.Mult):
            if left_pi and right_pi:
                raise ValueError("calculate cannot multiply two pi terms")
            term, number = (left, right) if left_pi else (right, left)
            if type(number) not in (int, float):
                raise ValueError("calculate pi multiplication requires a number")
            return _PiTerm(term.coefficient * number)
        if isinstance(operator, (ast.Add, ast.Sub)):
            if not (left_pi and right_pi):
                raise ValueError("calculate cannot add a pi term to a plain number")
            sign = 1 if isinstance(operator, ast.Add) else -1
            return _PiTerm(left.coefficient + sign * right.coefficient)
        if isinstance(operator, ast.Div):
            if not left_pi or right_pi or type(right) not in (int, float):
                raise ValueError("calculate pi division requires a pi term divided by a number")
            if right == 0:
                raise ValueError("calculate cannot divide by zero")
            return _PiTerm(left.coefficient / right)
        raise ValueError("calculate supports only +, -, *, and / with pi")

    def check_result(value: object) -> object:
        if isinstance(value, _PiTerm):
            coefficient = value.coefficient
            if type(coefficient) is int:
                if coefficient.bit_length() > 4096:
                    raise ValueError("calculate result is too large")
            elif not math.isfinite(coefficient) or abs(coefficient) > 10**12:
                raise ValueError("calculate float result is out of range")
        elif type(value) is int:
            if value.bit_length() > 4096:
                raise ValueError("calculate result is too large")
        elif type(value) is float:
            if not math.isfinite(value) or abs(value) > 10**12:
                raise ValueError("calculate float result is out of range")
        elif isinstance(value, str):
            if len(value) > max_sequence:
                raise ValueError("calculate string result is too long")
        elif isinstance(value, (list, tuple)):
            if len(value) > max_sequence:
                raise ValueError("calculate sequence result is too long")
            if any(isinstance(item, _PiTerm) for item in value):
                raise ValueError("calculate sequences cannot contain pi terms")
        elif isinstance(value, range):
            if abs(value.start) > 10**12 or abs(value.stop) > 10**12:
                raise ValueError("calculate range operands are too large")
        else:
            raise ValueError("calculate result has an unsupported type")
        return value

    def evaluate(node: ast.AST, depth: int = 0) -> object:
        if depth > 32:
            raise ValueError("calculate expression is too deeply nested")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, str):
            result: object = node.value
        elif isinstance(node, ast.List):
            if len(node.elts) > max_sequence:
                raise ValueError("calculate list is too long")
            result = [evaluate(element, depth + 1) for element in node.elts]
        elif isinstance(node, ast.Tuple):
            if len(node.elts) > max_sequence:
                raise ValueError("calculate tuple is too long")
            result = tuple(evaluate(element, depth + 1) for element in node.elts)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand, depth + 1)
            if isinstance(value, _PiTerm):
                coefficient = value.coefficient
                result = _PiTerm(coefficient if isinstance(node.op, ast.UAdd) else -coefficient)
            else:
                if type(value) not in (int, float):
                    raise ValueError("calculate unary operators require numbers")
                result = value if isinstance(node.op, ast.UAdd) else -value
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            if isinstance(left, _PiTerm) or isinstance(right, _PiTerm):
                result = evaluate_pi(node.op, left, right)
            else:
                if type(left) is not int or type(right) is not int:
                    raise ValueError("calculate arithmetic requires integers")
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                    raise ValueError("calculate cannot divide by zero")
                result = operations[type(node.op)](left, right)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            if isinstance(left, _PiTerm) or isinstance(right, _PiTerm):
                raise ValueError("calculate does not support pi in powers")
            if type(left) is not int or type(right) is not int:
                raise ValueError("calculate exponentiation requires integers")
            if right < 0 or right > 1000:
                raise ValueError("calculate exponent must be between 0 and 1000")
            result = left ** right
        elif isinstance(node, ast.Name) and node.id == "pi":
            result = _PiTerm(1)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            arguments = [evaluate(argument, depth + 1) for argument in node.args]
            if node.func.id == "len" and len(arguments) == 1 and isinstance(
                arguments[0], (list, tuple, str, range),
            ):
                result = len(arguments[0])
            elif node.func.id == "range" and 1 <= len(arguments) <= 3 and all(
                type(argument) is int for argument in arguments
            ):
                result = range(*arguments)
            elif node.func.id == "sorted" and len(arguments) == 1:
                value = arguments[0]
                if type(value) not in (list, tuple):
                    raise ValueError("calculate sorted requires a list or tuple")
                if any(type(item) not in (int, float, str) for item in value):
                    raise ValueError("calculate sorted requires int, float, or string elements")
                if not (
                    all(type(item) is str for item in value)
                    or all(type(item) in (int, float) for item in value)
                ):
                    raise ValueError("calculate sorted requires all numbers or all strings")
                result = sorted(value)
            else:
                raise ValueError("calculate supports only len, range, and sorted calls")
        elif isinstance(node, ast.Subscript):
            value = evaluate(node.value, depth + 1)
            if isinstance(node.slice, ast.Slice):
                raise ValueError("calculate does not support slicing")
            index = evaluate(node.slice, depth + 1)
            if type(index) is not int or not isinstance(value, (list, tuple, str, range)):
                raise ValueError("calculate indexing requires an integer index")
            try:
                result = value[index]
            except IndexError as exc:
                raise ValueError("calculate index is out of range") from exc
        else:
            raise ValueError("calculate accepts bounded Python literal expressions only")
        return check_result(result)

    final = evaluate(tree.body)
    if isinstance(final, _PiTerm):
        coefficient = final.coefficient
        if type(coefficient) is float and coefficient.is_integer():
            coefficient = int(coefficient)
        if coefficient == 0:
            return "0"
        if coefficient == 1:
            return "pi"
        if coefficient == -1:
            return "-pi"
        if type(coefficient) is float:
            return f"{json.dumps(coefficient)} * pi"
        return f"{coefficient} * pi"
    if type(final) is int:
        return str(final)
    if type(final) is float:
        if final.is_integer():
            return str(int(final))
        return json.dumps(final)
    if isinstance(final, str):
        return final
    if isinstance(final, (list, tuple)):
        return json.dumps(list(final), ensure_ascii=False)
    raise ValueError("calculate result must be a number, string, or sequence")


def _wikipedia(query: str) -> ToolReply:
    """Return the leading English Wikipedia result as bounded plain text."""
    if len(query) > 300:
        raise ValueError("wikipedia query exceeds 300 characters")
    parameters = urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": 1,
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "redirects": 1,
        "format": "json",
        "formatversion": 2,
    })
    request = Request(
        f"https://en.wikipedia.org/w/api.php?{parameters}",
        headers={"User-Agent": "gllm/1.0 (bounded factual QA lookup)"},
    )
    try:
        with urlopen(request, timeout=WIKIPEDIA_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read(MAX_OUTPUT_CHARS + 1))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return ToolReply("", f"Wikipedia lookup failed: {exc}", 1)
    pages = payload.get("query", {}).get("pages", []) if isinstance(payload, dict) else []
    if not pages:
        return ToolReply("", f"Wikipedia has no result for: {query}", 1)
    page = pages[0]
    title = page.get("title")
    extract = page.get("extract")
    if not isinstance(title, str) or not isinstance(extract, str) or not extract.strip():
        return ToolReply("", f"Wikipedia returned no readable extract for: {query}", 1)
    extract = extract.strip()
    if len(extract) > MAX_WIKIPEDIA_EXTRACT_CHARS:
        extract = extract[:MAX_WIKIPEDIA_EXTRACT_CHARS].rsplit(" ", 1)[0] + "…"
    url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
    return _text_reply(f"Title: {title}\nURL: {url}\nExtract: {extract}")


def _local_database(workspace: Path, query: str) -> ToolReply:
    """Search bounded UTF-8 records under the workspace's knowledge directory."""
    if len(query) > 300:
        raise ValueError("local_database query exceeds 300 characters")
    root = workspace / "knowledge"
    if not root.is_dir():
        return ToolReply("", "not found", 1)
    terms = {
        word.lower() for word in _WORD_QUERY.findall(query)
        if word.lower() not in _QUERY_STOPWORDS
    }
    if not terms:
        return ToolReply("", "not found", 1)
    matches: list[tuple[int, str]] = []
    visited = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        visited += 1
        if visited > MAX_SEARCH_FILES:
            break
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        for line_number, line in enumerate(text.splitlines(), 1):
            lowered = line.lower()
            score = sum(term in lowered for term in terms)
            if score:
                excerpt = line if len(line) <= 1000 else line[:997] + "..."
                relative = path.relative_to(workspace).as_posix()
                matches.append((score, f"{relative}:{line_number}:{excerpt}"))
    if not matches:
        return ToolReply("", "not found", 1)
    matches.sort(key=lambda item: (-item[0], item[1]))
    return _text_reply("\n".join(text for _, text in matches[:20]))


def _run_command(workspace: Path, name: str, arguments: dict[str, object]) -> ToolReply:
    """Run an approved program with the argv the model requested."""
    if not _PROGRAM_NAME.fullmatch(name):
        raise ValueError("tool names must be a program name without path separators")
    _validate_arguments(arguments, {"args"})
    command_arguments = arguments["args"]
    if not isinstance(command_arguments, list) or any(
        not isinstance(argument, str) for argument in command_arguments
    ):
        raise ValueError("tool arguments must be an array of argument strings")
    try:
        result = subprocess.run(
            [name, *command_arguments],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"{name} timed out after {COMMAND_TIMEOUT_SECONDS} seconds"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not run {name}: {exc}") from exc
    return _process_reply(result)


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


def _text_reply(stdout: str, return_code: int = 0) -> ToolReply:
    """Wrap a tool message as a successful reply, bounded by the output limit."""
    if len(stdout) > MAX_OUTPUT_CHARS:
        stdout = stdout[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
    return ToolReply(stdout.rstrip("\n"), "", return_code)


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


def _run_git(workspace: Path, arguments: list[str]) -> ToolReply:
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

    return _process_reply(result)


def _run_python(workspace: Path, path: str) -> ToolReply:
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

    return _process_reply(result)


def _run_python_source(workspace: Path, code: str) -> ToolReply:
    if len(code) > MAX_FILE_CHARS:
        raise ValueError("run source exceeds the input size limit")
    try:
        result = subprocess.run(
            [sys.executable, "-"],
            cwd=workspace,
            input=code,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PYTHON_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(
            f"Python source timed out after {PYTHON_TIMEOUT_SECONDS} seconds"
        ) from exc
    except OSError as exc:
        raise ValueError(f"could not run Python source: {exc}") from exc

    return _process_reply(result)


def _process_reply(result: subprocess.CompletedProcess[str]) -> ToolReply:
    """Report a subprocess run as stdout, stderr, and its exit status."""
    def bound(text: str) -> str:
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS] + "\n[output truncated]"
        return text.rstrip("\n")

    return ToolReply(bound(result.stdout), bound(result.stderr), result.returncode)
