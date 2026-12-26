"""Fail-closed GRPO rewards for answer candidates executed with Bubblewrap."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path

from gllm import ParseError
from gllm.tool_call import parse_tool_call


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    uid = os.getuid()
    owned_processes = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid == uid:
                owned_processes += sum(1 for _ in (entry / "task").iterdir())
        except OSError:
            pass
    process_limit = owned_processes + 64
    resource.setrlimit(resource.RLIMIT_NPROC, (process_limit, process_limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024,) * 2)


def _sandbox(command: list[str], workdir: Path) -> subprocess.CompletedProcess[str] | None:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None
    arguments = [
        bwrap, "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
        "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--bind", str(workdir), "/work",
        "--chdir", "/work", "--clearenv", "--setenv", "HOME", "/work",
        "--setenv", "PATH", "/usr/bin:/bin", *command,
    ]
    try:
        return subprocess.run(
            arguments, text=True, capture_output=True, timeout=4,
            preexec_fn=_limits, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _python_result(source: str) -> tuple[bool, tuple[int, str] | None]:
    with tempfile.TemporaryDirectory(prefix="gllm-grpo-python-") as directory:
        root = Path(directory)
        (root / "answer.py").write_text(source, encoding="utf-8")
        compiled = _sandbox(["python3", "-m", "py_compile", "answer.py"], root)
        if compiled is None or compiled.returncode:
            return False, None
        executed = _sandbox(["python3", "answer.py"], root)
        if executed is None:
            return True, None
        return True, (executed.returncode, executed.stdout[:4096])


def _cpp_result(source: str) -> tuple[bool, tuple[int, str] | None]:
    with tempfile.TemporaryDirectory(prefix="gllm-grpo-cpp-") as directory:
        root = Path(directory)
        (root / "answer.cpp").write_text(source, encoding="utf-8")
        compiled = _sandbox([
            "g++", "-std=c++20", "-O0", "answer.cpp", "-o", "answer",
        ], root)
        if compiled is None or compiled.returncode:
            syntax = _sandbox(["g++", "-std=c++20", "-fsyntax-only", "answer.cpp"], root)
            return bool(syntax is not None and not syntax.returncode), None
        executed = _sandbox(["./answer"], root)
        if executed is None:
            return True, None
        return True, (executed.returncode, executed.stdout[:4096])


REWARD_STRATEGIES = (
    "prefer_correct_and_shortest_answer",
    "prefer_correct_and_longest_answer",
)
BREVITY_WEIGHT = 0.1
BREVITY_SCALE = 200


def _brevity_bonus(candidate: str, strategy: str) -> float:
    """Secondary length preference within a correctness tier, capped below the
    smallest tier gap (0.25) so correctness always dominates length."""
    length = len(candidate.strip())
    if strategy == "prefer_correct_and_shortest_answer":
        return BREVITY_WEIGHT / (1.0 + length / BREVITY_SCALE)
    if strategy == "prefer_correct_and_longest_answer":
        return BREVITY_WEIGHT * length / (length + BREVITY_SCALE)
    raise ValueError(f"unknown reward strategy: {strategy}")


def _tool_call_tier(candidate: str, expected: str) -> float:
    """Structural credit for tool calls: the right tool with wrong arguments
    beats the wrong tool, and matching argument names beat wrong values."""
    try:
        wanted = parse_tool_call(expected.strip())
        given = parse_tool_call(candidate.strip())
    except (ParseError, TypeError, ValueError):
        return 0.0
    if given.name != wanted.name:
        return 0.0
    if given.arguments == wanted.arguments:
        return 1.0
    if given.arguments.keys() == wanted.arguments.keys():
        return 0.75
    return 0.5


def answer_reward(
    question: str,
    candidate: str,
    expected: str,
    output_type: str,
    strategy: str = "prefer_correct_and_shortest_answer",
) -> float:
    """Reward correctness first, with structural partial credit for tool calls,
    then apply the length strategy within each tier."""
    if strategy not in REWARD_STRATEGIES:
        raise ValueError(f"unknown reward strategy: {strategy}")
    if candidate.strip() == expected.strip():
        tier = 1.0
    elif candidate.lstrip().startswith("<tool>") or expected.lstrip().startswith("<tool>"):
        tier = _tool_call_tier(candidate, expected)
    elif output_type != "code" or candidate.lstrip().startswith("<fork>"):
        tier = 0.0
    else:
        cpp = "C++" in question or "#include" in expected or "std::" in expected
        evaluator = _cpp_result if cpp else _python_result
        candidate_valid, candidate_result = evaluator(candidate)
        if not candidate_valid:
            tier = 0.0
        else:
            expected_valid, expected_result = evaluator(expected)
            if (
                expected_valid
                and candidate_result is not None
                and candidate_result == expected_result
            ):
                tier = 0.75
            else:
                tier = 0.25
    return tier + _brevity_bonus(candidate, strategy)
