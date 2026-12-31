from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any, TypeVar

import torch
import torch.profiler
from torch import Tensor
from torch.nn import functional as F

import generate_code_answers
import generate_code_classes
import generate_code_composition
import generate_cpp_exceptions
import generate_code_generation
import generate_code_refactorings
import generate_code_run_requests
import generate_code_translation_examples
import generate_code_json_conversion
import generate_code_translations
import generate_coding_algorithms
import generate_coding_basics
import generate_coding_dynamic_programming
import generate_coding_functions
import generate_coding_python_arithmetic
import generate_coding_sorting
import generate_design_patterns
import generate_fact_lookup
import generate_file_io
import generate_hf_nl2bash_1
import generate_hf_nl2bash_2
import generate_hf_nl2bash_regex
import generate_logic_chain_of_thought
import generate_logic_expert
import generate_math
import generate_math_practice
import generate_math_identities
import generate_math_fractions
import generate_math_signed_arithmetic
import generate_math_simplification
import generate_math_statistics
import generate_measurement_file_physics
import generate_networking
import generate_openmp
import generate_physics_expert
import generate_physics_mechanics
import generate_physics_narrative
import generate_physics_predictions
import generate_physics_practice
import generate_python_exceptions
import generate_reply_archive
import generate_reply_basics
import generate_reply_build
import generate_reply_compare
import generate_reply_network
import generate_reply_shell
import generate_reply_system
import generate_reply_text
import generate_reply_workspace
import generate_routing_generalization
import generate_routing_linux_readonly
import generate_stack_trace_fixes
import generate_tool_routing
import generate_tools_practice
import generate_unit_tests
import generate_unix_archive
import generate_unix_bash
import generate_unix_compare
import generate_unix_compilation
import generate_unix_curl
import generate_unix_curriculum
import generate_unix_files
import generate_unix_history
import generate_unix_python
import generate_unix_routing
import generate_unix_routing_nl2bash
import generate_unix_ruby
import generate_unix_sequences
import generate_unix_shell
import generate_unix_system
import generate_unix_text
import generate_unix_wget
import generate_wikipedia
from gllm import ParseError, RelationalGraphPredictor
from gllm.bpe import ByteBPE
from gllm.completion_syntax import (
    CODE_LANGUAGES_BY_SUFFIX,
)
from gllm.muon import Muon
from gllm.parse_warnings import take_parser_warnings
from gllm.physics_graph import PHYSICS_LABELS, PHYSICS_RELATIONS
from gllm.prose_graph import PROSE_LABELS, PROSE_RELATIONS
from gllm.tree_sitter_relations import TREE_SITTER_RELATION_NAMES

__all__ = [
    "ANSWER_END",
    "ANSWER_HISTORY_RELATION",
    "ANSWER_HISTORY_WIDTH",
    "ANSWER_MEMORY_RELATION",
    "ANSWER_MEMORY_SLOTS",
    "ANSWER_SYNTAX_TOKEN_RELATION",
    "ANSWER_TOKEN_PREFIX",
    "BYTE_TOKENIZER",
    "CODE_OUTPUT_REQUEST",
    "CONTEXT_INPUT_RELATION",
    "CONTEXT_SEQUENCE_BACKWARD_RELATION",
    "CONTEXT_SEQUENCE_FORWARD_RELATION",
    "CONTEXT_SYNTAX_RELATION",
    "CONTEXT_SYNTAX_TOKEN_RELATION",
    "COPY_CANDIDATE_SLOTS",
    "HISTORY_CONTEXT_TYPES",
    "INPUT_RELATIONS",
    "LOGIC_OUTPUT_REQUEST",
    "OUTPUT_TYPE_INPUT_RELATION",
    "QUESTION_INPUT_RELATION",
    "QUESTION_SEQUENCE_BACKWARD_RELATION",
    "QUESTION_SEQUENCE_FORWARD_RELATION",
    "QUESTION_SYNTAX_RELATION",
    "QUESTION_SYNTAX_TOKEN_RELATION",
    "ROTARY_RELATIONS",
    "SAME_SYMBOL_RELATION",
    "SYMBOL_COPY_RELATION",
    "SYNTAX_RELATION_BACKWARD_RELATION",
    "SYNTAX_RELATION_FORWARD_RELATION",
    "TOOL_CONTENT_WEIGHT",
    "TOOL_CONTEXT_TYPES",
    "TOOL_TEMPLATE_WEIGHT",
    "ContextEntry",
    "InputFile",
    "answer_memory_candidate",
    "answer_memory_keep_targets",
    "ParsedGraph",
    "_answer_target_metadata",
    "_input_files",
    "_parse_qa_record",
    "_production_symbol",
    "_qa_jsonl_record",
    "_text_answer_graph",
    "_validate_answer",
    "requested_output_type",
]


MASK_LABEL = "<MASK>"
UNKNOWN_LABEL = "<UNK>"
UNKNOWN_RELATION = "<UNK_RELATION>"
WORKLOADS = ("qa",)
METRIC_COLUMNS = (
    "epoch", "elapsed_seconds", "epoch_seconds", "train_loss", "interval_train_loss",
    "validation_loss",
    "train_perplexity", "validation_perplexity", "validation_accuracy",
    "adamw_learning_rate", "muon_learning_rate",
    "parser_warnings", "tree_sitter_fallbacks", "parse_timeout_warnings",
    *(f"{split}_{workload}_{metric}"
      for workload in WORKLOADS
      for split, metrics in (("train", ("loss", "targets")), ("validation", ("loss", "targets", "accuracy")))
      for metric in metrics),
    "layers", "dtype", "hidden_dim", "parameters", "ffn_multiplier",
)
Sample = TypeVar("Sample")
RESUME_CHECKPOINT_SUFFIX = re.compile(r"[0-9]{8}T[0-9]{12}Z\.pt")
LOGGER = logging.getLogger("gllm.train")
STDERR_LOGGER = logging.getLogger("gllm.train.stderr")


class ParseValueError(ValueError):
    """Raised when parsed training data violates a semantic constraint."""


@dataclass(frozen=True)
class EpochGenerator:
    name: str
    priority: int
    grammar: str
    variants: int


@dataclass(frozen=True)
class PreferenceCandidate:
    example: CompletionExample
    reward: float


EPOCH_GENERATORS = {
    "coding_algorithms": generate_coding_algorithms,
    "coding_basics": generate_coding_basics,
    "coding_sorting": generate_coding_sorting,
    "file_io": generate_file_io,
    "design_patterns": generate_design_patterns,
    "fact_lookup": generate_fact_lookup,
    "code_classes": generate_code_classes,
    "code_composition": generate_code_composition,
    "logic_reasoning": generate_logic_expert,
    "logic_chain_of_thought": generate_logic_chain_of_thought,
    "math_practice": generate_math_practice,
    "math": generate_math,
    "math_identities": generate_math_identities,
    "math_fractions": generate_math_fractions,
    "math_signed_arithmetic": generate_math_signed_arithmetic,
    "math_simplification": generate_math_simplification,
    "math_statistics": generate_math_statistics,
    "physics_expert": generate_physics_expert,
    "physics_narrative": generate_physics_narrative,
    "physics_file_measurements": generate_measurement_file_physics,
    "physics_mechanics": generate_physics_mechanics,
    "physics_predictions": generate_physics_predictions,
    "physics_practice": generate_physics_practice,
    "code_refactorings": generate_code_refactorings,
    "code_run_requests": generate_code_run_requests,
    "code_translations": generate_code_translations,
    "networking": generate_networking,
    "stack_trace_fixes": generate_stack_trace_fixes,
    "unit_tests": generate_unit_tests,
    "code_answers": generate_code_answers,
    "code_generation": generate_code_generation,
    "code_translation_examples": generate_code_translation_examples,
    "code_json_conversion": generate_code_json_conversion,
    "coding_dynamic_programming": generate_coding_dynamic_programming,
    "coding_functions": generate_coding_functions,
    "coding_python_arithmetic": generate_coding_python_arithmetic,
    "python_exceptions": generate_python_exceptions,
    "cpp_exceptions": generate_cpp_exceptions,
    "openmp": generate_openmp,
    "routing_synthetic": generate_tool_routing,
    "routing_generalization": generate_routing_generalization,
    "routing_linux_readonly": generate_routing_linux_readonly,
    "unix_text": generate_unix_text,
    "unix_compare": generate_unix_compare,
    "unix_archive": generate_unix_archive,
    "unix_files": generate_unix_files,
    "unix_shell": generate_unix_shell,
    "unix_system": generate_unix_system,
    "reply_basics": generate_reply_basics,
    "reply_text": generate_reply_text,
    "reply_shell": generate_reply_shell,
    "reply_system": generate_reply_system,
    "reply_compare": generate_reply_compare,
    "reply_archive": generate_reply_archive,
    "reply_build": generate_reply_build,
    "reply_network": generate_reply_network,
    "reply_workspace": generate_reply_workspace,
    "unix_python": generate_unix_python,
    "unix_ruby": generate_unix_ruby,
    "unix_bash": generate_unix_bash,
    "unix_curl": generate_unix_curl,
    "unix_wget": generate_unix_wget,
    "unix_compilation": generate_unix_compilation,
    "unix_history": generate_unix_history,
    "unix_sequences": generate_unix_sequences,
    "unix_curriculum": generate_unix_curriculum,
    "unix_routing": generate_unix_routing,
    "unix_routing_nl2bash": generate_unix_routing_nl2bash,
    "tools_practice": generate_tools_practice,
    "hf_nl2bash_1": generate_hf_nl2bash_1,
    "hf_nl2bash_2": generate_hf_nl2bash_2,
    "hf_nl2bash_regex": generate_hf_nl2bash_regex,
    "wikipedia": generate_wikipedia,
}


def _preprocessing_progress(items: Sequence[Sample], label: str) -> Iterator[Sample]:
    total = len(items)
    if not total:
        return
    interactive = sys.stderr.isatty()
    interval = 0.25 if interactive else 10.0
    started = last_update = monotonic()

    def show(done: int, elapsed: float) -> None:
        filled = 20 * done // total
        bar = "#" * filled + "-" * (20 - filled)
        STDERR_LOGGER.info(
            "%s [%s] %d/%d (%.1fs)", label, bar, done, total, elapsed,
        )

    show(0, 0)
    for done, item in enumerate(items, 1):
        yield item
        now = monotonic()
        if done == total or now - last_update >= interval:
            show(done, now - started)
            last_update = now


def _resume_checkpoints(output: Path) -> list[Path]:
    prefix = f"{output.name}.resume-"
    return sorted(
        path for path in output.parent.iterdir()
        if path.is_file() and path.name.startswith(prefix)
        and RESUME_CHECKPOINT_SUFFIX.fullmatch(path.name[len(prefix):])
    ) if output.parent.is_dir() else []


def _save_periodic_checkpoint(output: Path, payload: dict[str, Any]) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output.with_name(f"{output.name}.resume-{timestamp}.pt")
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    for path in _resume_checkpoints(output)[:-3]:
        path.unlink(missing_ok=True)
    return destination


def _checkpoint_improved(
    best_epoch: int,
    best_validation_accuracy: float,
    best_validation_loss: float,
    validation_accuracy: float,
    validation_loss: float,
    min_improvement: float,
) -> bool:
    """Decide whether an epoch deserves to become the saved checkpoint.

    Selection runs on validation answer-token accuracy: a router that keeps
    answering correctly while its loss drifts up is still the better model,
    which is exactly what a loss-only rule throws away. Loss only breaks ties,
    so equal accuracy prefers the sharper distribution. Non-finite validation
    metrics never improve: a diverged epoch must not become the saved
    checkpoint.
    """
    if not math.isfinite(validation_accuracy) or not math.isfinite(validation_loss):
        return False
    if best_epoch == 0:
        return True
    if validation_accuracy > best_validation_accuracy * (1.0 + min_improvement):
        return True
    return (
        validation_accuracy >= best_validation_accuracy
        and validation_loss < best_validation_loss * (1.0 - min_improvement)
    )


def _training_improved(
    best_train_loss: float, train_loss: float, min_improvement: float,
) -> bool:
    return train_loss < best_train_loss * (1.0 - min_improvement)


def _next_stale_epochs(
    stale_epochs: int, training_improved: bool, validation_improved: bool,
) -> int:
    return 0 if training_improved or validation_improved else stale_epochs + 1


def _can_early_stop(curriculum_stage: int, priority_levels: Sequence[int]) -> bool:
    """Only stop after every configured curriculum priority has become active."""
    return curriculum_stage == len(priority_levels) - 1


class NonfiniteStreakBreaker:
    """Abort training when non-finite losses persist across consecutive batches.

    Skipping a non-finite batch leaves the diverged weights untouched, so a
    sustained streak means training cannot recover on its own; continuing would
    only burn compute on no-op steps.
    """

    def __init__(self, max_streak: int) -> None:
        self.max_streak = max_streak
        self.streak = 0

    def record(self, finite: bool, *, epoch: int, batch: int) -> None:
        if finite:
            self.streak = 0
            return
        self.streak += 1
        if self.streak >= self.max_streak:
            raise RuntimeError(
                f"epoch={epoch} batch={batch}: {self.streak} consecutive non-finite "
                f"losses (limit {self.max_streak}); training has diverged. Lower the "
                f"learning rate or train in a wider precision."
            )


def _model_metric_values(
    model: RelationalGraphPredictor, args: argparse.Namespace,
) -> tuple[int, str, int, int, int]:
    return (
        args.layers,
        args.precision,
        args.hidden_dim,
        sum(parameter.numel() for parameter in model.parameters()),
        args.ffn_multiplier,
    )


def _perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


def _interval_loss(
    loss_sums: dict[str, float], weight_sums: dict[str, float],
    last_loss_sums: dict[str, float], last_weight_sums: dict[str, float],
) -> float | None:
    """Mean loss over the targets seen since the previous metrics row.

    The cumulative average hides divergence because skipped non-finite batches
    never enter it; the interval loss exposes it within one logging interval.
    """
    weight_delta = sum(weight_sums.values()) - sum(last_weight_sums.values())
    if weight_delta <= 0:
        return None
    loss_delta = sum(loss_sums.values()) - sum(last_loss_sums.values())
    return loss_delta / weight_delta


from gllm.input_files import InputFile, _input_files
from gllm.text_answer_graph import (
    ANSWER_END,
    ANSWER_HISTORY_RELATION,
    ANSWER_HISTORY_WIDTH,
    ANSWER_MEMORY_RELATION,
    ANSWER_MEMORY_SLOTS,
    ANSWER_SYNTAX_TOKEN_RELATION,
    ANSWER_TOKEN_PREFIX,
    BYTE_TOKENIZER,
    CODE_OUTPUT_REQUEST,
    CONTEXT_INPUT_RELATION,
    CONTEXT_SEQUENCE_BACKWARD_RELATION,
    CONTEXT_SEQUENCE_FORWARD_RELATION,
    CONTEXT_SYNTAX_RELATION,
    CONTEXT_SYNTAX_TOKEN_RELATION,
    COPY_CANDIDATE_SLOTS,
    HISTORY_CONTEXT_TYPES,
    INPUT_RELATIONS,
    LOGIC_OUTPUT_REQUEST,
    OUTPUT_TYPE_INPUT_RELATION,
    QUESTION_INPUT_RELATION,
    QUESTION_SEQUENCE_BACKWARD_RELATION,
    QUESTION_SEQUENCE_FORWARD_RELATION,
    QUESTION_SYNTAX_RELATION,
    QUESTION_SYNTAX_TOKEN_RELATION,
    ROTARY_RELATIONS,
    SAME_SYMBOL_RELATION,
    SYMBOL_COPY_RELATION,
    SYNTAX_RELATION_BACKWARD_RELATION,
    SYNTAX_RELATION_FORWARD_RELATION,
    TOOL_CONTENT_WEIGHT,
    TOOL_CONTEXT_TYPES,
    TOOL_TEMPLATE_WEIGHT,
    ContextEntry,
    ParsedGraph,
    _answer_target_metadata,
    answer_memory_candidate,
    answer_memory_keep_targets,
    _parse_qa_record,
    _production_symbol,
    _qa_jsonl_record,
    _text_answer_graph,
    _validate_answer,
    requested_output_type,
)

TEXT_COMPLETION_WINDOW = 128
COPY_POINTER_LOSS_WEIGHT = 0.5
MEMORY_KEEP_LOSS_WEIGHT = 0.2
COPY_POINTER_LEARNING_RATE_MULTIPLIER = 10.0
COPY_CONTEXT_LOGIT_SCALE = 10.0
COPY_CONTEXT_LEARNING_RATE_MULTIPLIER = 300.0
# Bump whenever graph construction, relation names, or copy-candidate slots change.
# Checkpoints trained on an earlier layout cannot be loaded or resumed safely.
TRAINING_FORMAT = "jsonl-qa-byte-bpe-v43"
CODE_SUFFIXES = frozenset(CODE_LANGUAGES_BY_SUFFIX)
CANDIDATE_OBJECTIVES = ("cross_entropy", "grpo")


@dataclass(frozen=True)
class CompletionExample:
    source: str
    context: list[ContextEntry]
    question: str
    answer: str
    output_type: str
    epoch: int
    required_grammar: str = "general"
    code_hint: str | None = None

    def graphs(
        self, tokenizer: ByteBPE, *, answer_history_width: int = ANSWER_HISTORY_WIDTH,
        answer_memory_slots: int = ANSWER_MEMORY_SLOTS, pause_tokens: int = 0,
    ) -> list[ParsedGraph]:
        if type(answer_memory_slots) is not int or answer_memory_slots < 0:
            raise ValueError("answer_memory_slots must be a nonnegative integer")
        if type(pause_tokens) is not int or pause_tokens < 0:
            raise ValueError("pause_tokens must be a nonnegative integer")
        window_language = "cpp" if self.code_hint == "cpp_bnf" else self.code_hint
        tokens = tokenizer.encode(self.answer)
        weights, categories = _answer_target_metadata(self.answer, tokenizer)
        keep_all = answer_memory_keep_targets(tokens, tokenizer)
        record = _qa_jsonl_record(
            self.context, self.question, self.answer, self.epoch, self.output_type,
        )
        try:
            graphs: list[ParsedGraph] = []
            memory: list[int] = []
            for start in range(0, len(tokens), TEXT_COMPLETION_WINDOW):
                end = min(start + TEXT_COMPLETION_WINDOW, len(tokens))
                includes_end = end == len(tokens)
                target_weights = [*weights[start:end]]
                target_categories = [*categories[start:end]]
                target_memory_keep = list(keep_all[start:end])
                if includes_end:
                    target_weights.append(weights[-1])
                    target_categories.append(categories[-1])
                    target_memory_keep.append(False)
                graphs.append(_text_answer_graph(
                    self.source, record, complete_answer=False, code_hint=window_language,
                    tokenizer=tokenizer,
                    answer_prefix_tokens=tokens[max(0, start - TEXT_COMPLETION_WINDOW):start],
                    answer_tokens=tokens[start:end],
                    answer_memory_tokens=memory if answer_memory_slots else None,
                    target_weights=target_weights,
                    target_categories=target_categories,
                    required_grammar=self.required_grammar,
                    answer_history_width=answer_history_width,
                    pause_tokens=pause_tokens,
                    include_answer_end=includes_end,
                    memory_keep_targets=target_memory_keep,
                ))
                if answer_memory_slots:
                    for index in range(start, end):
                        token = tokens[index]
                        if keep_all[index] and token not in memory:
                            memory.append(token)
                    memory = memory[-answer_memory_slots:]
            return graphs
        except ParseError as exc:
            raise ParseError(f"{self.source}: {exc}") from exc


def _qa_example_groups(
    paths: list[Path], *, show_progress: bool = False,
    required_grammars: dict[Path, str] | None = None,
) -> list[list[CompletionExample]]:
    groups: dict[tuple[str, str], list[CompletionExample]] = {}
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        records = _preprocessing_progress(lines, f"Validating {path.name}") if show_progress else iter(lines)
        for line_number, line in enumerate(records, 1):
            if not line.strip():
                continue
            source = f"{path}:{line_number}"
            try:
                record = _parse_qa_record(line)
                context = record["context"]
                question, answer = record["question"], record["answer"]
                if not answer.strip():
                    raise ValueError("training answer must be nonempty")
                base_context = [
                    entry for entry in context if entry["type"] not in TOOL_CONTEXT_TYPES
                ]
                if not base_context:
                    key = ("question", question)
                elif all(entry["type"] in HISTORY_CONTEXT_TYPES for entry in base_context):
                    first = base_context[0]
                    key = ("question", first.get("question") or first["text"])
                else:
                    key = ("context", json.dumps(base_context, sort_keys=True))
                _validate_answer(
                    question, answer,
                    code_hint="code" if record["output_type"] == "code" else None,
                )
                groups.setdefault(key, []).append(
                    CompletionExample(
                        source, context, question, answer, record["output_type"], record["epoch"],
                        (required_grammars or {}).get(path.resolve(), "general"),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{source}: {exc}") from exc
    return list(groups.values())


def _generated_example_groups(
    generator: EpochGenerator, epoch: int, seed: int,
    cache: dict[tuple[EpochGenerator, int, int], list[list[CompletionExample]]] | None = None,
) -> list[list[CompletionExample]]:
    key = (generator, epoch, seed)
    if cache is not None and key in cache:
        return cache[key]
    module = EPOCH_GENERATORS[generator.name]
    records = module.random_records(
        seed * 100003 + epoch, generator.variants,
    )
    groups: list[list[CompletionExample]] = []
    for index, record in enumerate(records, 1):
        source = f"generated:{generator.name}:{epoch}:{index}"
        line = json.dumps(record, separators=(",", ":"))
        fields = _parse_qa_record(line)
        context, question, answer = fields["context"], fields["question"], fields["answer"]
        _validate_answer(
            question, answer,
            code_hint="code" if fields["output_type"] == "code" else None,
        )
        groups.append([CompletionExample(
            source, context, question, answer, fields["output_type"],
            -1, generator.grammar,
        )])
    if cache is not None:
        cache[key] = groups
    return groups


def _generated_answer_tokens(
    generators: Sequence[EpochGenerator], epochs: int, seed: int, tokenizer: ByteBPE,
    cache: dict[tuple[EpochGenerator, int, int], list[list[CompletionExample]]] | None = None,
    parser_warnings: list[dict[str, str]] | None = None,
) -> set[int]:
    """Return target tokens supplied by every configured epoch generator.

    Groups are cached when a cache is provided so the training epoch loop can
    reuse them instead of regenerating and revalidating every record.
    """
    tokens: set[int] = set()
    for epoch in range(1, epochs + 1):
        for generator in generators:
            tokens.update(
                _answer_tokens(
                    _generated_example_groups(generator, epoch, seed, cache), tokenizer,
                )
            )
        if parser_warnings is not None and generators:
            drain_parser_warnings(parser_warnings, f"epoch {epoch} generated data")
    return tokens


def _qa_training_groups(
    paths: list[Path], *, pause_tokens: int = 0,
) -> list[list[ParsedGraph]]:
    return [
        [
            graph for example in group
            for graph in example.graphs(BYTE_TOKENIZER, pause_tokens=pause_tokens)
        ]
        for group in _qa_example_groups(paths)
    ]


def _preference_groups(
    path: Path | None,
) -> list[list[PreferenceCandidate]]:
    if path is None:
        return []
    groups: list[list[PreferenceCandidate]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        source = f"{path}:{line_number}"
        record = json.loads(line)
        if set(record) != {"context", "question", "output_type", "candidates"}:
            raise ValueError(f"{source}: invalid GRPO preference record")
        candidates = record["candidates"]
        if not isinstance(candidates, list) or len(candidates) < 2:
            raise ValueError(f"{source}: candidates must contain at least two answers")
        group: list[PreferenceCandidate] = []
        for index, candidate in enumerate(candidates, 1):
            if (
                not isinstance(candidate, dict)
                or set(candidate) != {"answer", "reward"}
                or not isinstance(candidate["answer"], str)
                or not candidate["answer"]
                or type(candidate["reward"]) not in (int, float)
                or not math.isfinite(candidate["reward"])
            ):
                raise ValueError(f"{source}: invalid candidate {index}")
            fields = _parse_qa_record(_qa_jsonl_record(
                record["context"], record["question"], candidate["answer"],
                output_type=record["output_type"],
            ))
            _validate_answer(
                fields["question"], fields["answer"],
                code_hint="code" if fields["output_type"] == "code" else None,
            )
            group.append(PreferenceCandidate(
                CompletionExample(
                    f"{source}:{index}", fields["context"], fields["question"],
                    fields["answer"], fields["output_type"], -1,
                ),
                float(candidate["reward"]),
            ))
        if len({candidate.example.answer for candidate in group}) != len(group):
            raise ValueError(f"{source}: candidate answers must be distinct")
        groups.append(group)
    if not groups:
        raise ValueError(f"{path}: no GRPO preference groups")
    return groups

@dataclass(frozen=True)
class TensorGraph:
    source: str
    epoch: int
    node_ids: Tensor
    labels: tuple[str, ...]
    edge_index_by_relation: dict[int, Tensor]
    edge_weight_by_relation: dict[int, Tensor]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    target_nodes: tuple[int, ...] = ()
    target_weights: tuple[float, ...] = ()
    target_categories: tuple[str, ...] = ()
    candidate_nodes: tuple[int, ...] = ()
    candidate_target: int = -1
    copy_start_candidates: tuple[tuple[int, int], ...] = ()
    copy_start_targets: tuple[bool, ...] = ()
    copy_start_contexts: tuple[int, ...] = ()
    copy_continuation_candidates: tuple[tuple[tuple[int, int], ...], ...] = ()
    memory_keep_targets: tuple[bool, ...] = ()




def _split_graphs(
    graphs: list[Sample],
    validation_fraction: float,
    seed: int,
) -> tuple[list[Sample], list[Sample]]:
    indices = list(range(len(graphs)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, round(len(indices) * validation_fraction))
    validation_count = min(validation_count, len(indices) - 1)
    validation_indices = set(indices[:validation_count])
    train = [graph for index, graph in enumerate(graphs) if index not in validation_indices]
    validation = [graph for index, graph in enumerate(graphs) if index in validation_indices]
    return train, validation


def _answer_tokens(
    groups: Sequence[Sequence[CompletionExample]], tokenizer: ByteBPE,
) -> set[int]:
    return {
        token
        for group in groups
        for example in group
        for token in tokenizer.encode(example.answer)
    }


def _relocate_uncovered_random_validation_groups(
    train_groups: list[list[CompletionExample]],
    validation_groups: list[list[CompletionExample]],
    tokenizer: ByteBPE,
    known_tokens: Sequence[int],
) -> list[list[CompletionExample]]:
    """Keep random validation groups only when their tokens are trained.

    A shuffled holdout can single out a token class that never appears in
    training. Those groups move to training so every validation target has
    training signal; explicit validation sources are still checked strictly.
    """
    trained = set(known_tokens) | _answer_tokens(train_groups, tokenizer)
    kept: list[list[CompletionExample]] = []
    for group in validation_groups:
        tokens = _answer_tokens([group], tokenizer)
        if tokens - trained:
            train_groups.append(group)
            trained.update(tokens)
        else:
            kept.append(group)
    return kept


def _validate_validation_answer_vocabulary(
    train_groups: list[list[CompletionExample]],
    validation_groups: list[list[CompletionExample]],
    tokenizer: ByteBPE,
    known_tokens: Sequence[int] = (),
) -> None:
    """Require every validation target token to occur in a training answer."""
    training_tokens = set(known_tokens) | _answer_tokens(train_groups, tokenizer)
    missing: dict[int, list[str]] = defaultdict(list)
    for group in validation_groups:
        for example in group:
            for token in tokenizer.encode(example.answer):
                if token not in training_tokens and len(missing[token]) < 3:
                    missing[token].append(example.source)
    if not missing:
        return
    details = []
    for token, sources in sorted(missing.items()):
        piece = tokenizer.pieces[token].decode("utf-8", errors="backslashreplace")
        details.append(
            f"{tokenizer.token_label(token)}={piece!r} at {', '.join(sources)}"
        )
    raise ParseValueError(
        "validation answer tokens must also occur in training answers; missing:\n"
        + "\n".join(f"- {detail}" for detail in details)
    )


def _tensorize_graphs(
    graphs: list[ParsedGraph],
    label_to_id: dict[str, int],
    relation_to_id: dict[str, int],
) -> list[TensorGraph]:
    result: list[TensorGraph] = []
    unknown_relation_id = relation_to_id[UNKNOWN_RELATION]
    for graph in graphs:
        edges_by_relation: dict[int, list[tuple[int, int]]] = defaultdict(list)
        weights_by_relation: dict[int, list[float]] = defaultdict(list)
        for name, source, target, weight in graph.edges:
            relation_id = relation_to_id.get(name, unknown_relation_id)
            edges_by_relation[relation_id].append((source, target))
            weights_by_relation[relation_id].append(weight)

        edge_index_by_relation: dict[int, Tensor] = {}
        edge_weight_by_relation: dict[int, Tensor] = {}
        for relation_id, pairs in edges_by_relation.items():
            edge_index_by_relation[relation_id] = torch.tensor(
                pairs,
                dtype=torch.long,
            ).t().contiguous()
            edge_weight_by_relation[relation_id] = torch.tensor(
                weights_by_relation[relation_id],
                dtype=torch.float32,
            )

        node_ids = torch.tensor(
            [label_to_id.get(label, label_to_id[UNKNOWN_LABEL]) for label in graph.labels],
            dtype=torch.long,
        )
        result.append(
            TensorGraph(
                graph.source,
                graph.epoch,
                node_ids,
                graph.labels,
                edge_index_by_relation,
                edge_weight_by_relation,
                graph.parent_rules,
                graph.incident_relations,
                graph.target_nodes,
                graph.target_weights,
                graph.target_categories,
                graph.candidate_nodes,
                graph.candidate_target,
                tuple(
                    (slot, int(node_ids[node]))
                    for slot, node in graph.copy_start_candidates
                ),
                graph.copy_start_targets,
                graph.copy_start_contexts,
                tuple(
                    tuple(
                        (slot, int(node_ids[node])) for slot, node in candidates
                    )
                    for candidates in graph.copy_continuation_candidates
                ),
                graph.memory_keep_targets,
            )
        )
    return result


def _move_graph(
    graph: TensorGraph,
    device: torch.device,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor]]:
    return (
        graph.node_ids.to(device),
        {key: value.to(device) for key, value in graph.edge_index_by_relation.items()},
        {key: value.to(device) for key, value in graph.edge_weight_by_relation.items()},
    )




def _move_batch(
    graphs: list[TensorGraph], device: torch.device,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], Tensor]:
    if len(graphs) == 1:
        graph = graphs[0]
        return (*_move_graph(graph, device), torch.tensor(graph.target_nodes, dtype=torch.long, device=device))

    indices: dict[int, list[Tensor]] = defaultdict(list)
    weights: dict[int, list[Tensor]] = defaultdict(list)
    targets = []
    offset = 0
    for graph in graphs:
        targets.extend(offset + node for node in graph.target_nodes)
        for relation, edge_index in graph.edge_index_by_relation.items():
            indices[relation].append(edge_index + offset)
            weights[relation].append(graph.edge_weight_by_relation[relation])
        offset += graph.node_ids.numel()
    return (
        torch.cat([graph.node_ids for graph in graphs]).to(device),
        {relation: torch.cat(parts, dim=1).to(device) for relation, parts in indices.items()},
        {relation: torch.cat(parts).to(device) for relation, parts in weights.items()},
        torch.tensor(targets, dtype=torch.long, device=device),
    )


def _candidate_loss(
    scores: Tensor, labels: Tensor, objective: str,
) -> Tensor:
    if objective == "cross_entropy":
        return F.cross_entropy(
            scores.float(), labels, ignore_index=-1, reduction="sum",
        )
    if objective != "grpo":
        raise ValueError(f"unknown candidate objective: {objective}")
    valid = labels.ge(0)
    if not valid.any():
        return scores.float().sum() * 0.0
    valid_scores = scores[valid].float()
    valid_labels = labels[valid]
    candidate_ids = torch.arange(valid_scores.shape[1], device=scores.device)
    rewards = (candidate_ids.unsqueeze(0) == valid_labels.unsqueeze(1)).to(valid_scores.dtype)
    advantages = rewards - rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    advantages = torch.where(
        std > 0, advantages / std.clamp_min(1e-8), torch.zeros_like(advantages),
    )
    log_probs = F.log_softmax(valid_scores, dim=-1)
    return -(advantages * log_probs).sum()


def _answer_log_probability(
    model: RelationalGraphPredictor,
    graphs: list[TensorGraph],
    mask_id: int,
    device: torch.device,
) -> Tensor:
    """Teacher-forced mean log probability for one complete candidate answer."""
    total = torch.zeros((), device=device)
    targets = 0
    for graph in graphs:
        node_ids, edge_index, edge_weights, masked = _move_batch([graph], device)
        inputs = node_ids.clone()
        inputs[masked] = mask_id
        features = model.encode(
            inputs, edge_index, edge_weights, graph_sizes=[node_ids.numel()],
        )
        decoded = _decode_qa(model, features, masked, [graph])
        log_probs = F.log_softmax(decoded.logits.float(), dim=-1)
        total = total + log_probs.gather(1, node_ids[masked, None]).sum()
        targets += masked.numel()
    return total / max(targets, 1)


def _copy_candidate_pairs(
    graph: TensorGraph, target_index: int,
) -> tuple[tuple[int, int], ...]:
    if (
        target_index < len(graph.copy_start_targets)
        and graph.copy_start_targets[target_index]
    ):
        return graph.copy_start_candidates
    if target_index < len(graph.copy_continuation_candidates):
        return graph.copy_continuation_candidates[target_index]
    return ()


def _copy_pointer_heads(
    model: RelationalGraphPredictor,
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module | None] | None:
    start_head = getattr(model, "copy_start_head", None)
    continuation_head = getattr(model, "copy_continuation_head", None)
    if start_head is None or continuation_head is None:
        return None
    return start_head, continuation_head, getattr(model, "copy_context_head", None)


def _copy_context_ids(
    masked: Tensor,
    graphs: Sequence[TensorGraph],
    row_by_node: dict[int, int],
    device: torch.device,
) -> Tensor:
    context_ids = torch.zeros(
        (masked.shape[0],), device=device, dtype=torch.long,
    )
    node_offset = 0
    for graph in graphs:
        contexts = getattr(graph, "copy_start_contexts", ())
        for target_index, local_node in enumerate(graph.target_nodes):
            if target_index >= len(graph.copy_start_targets):
                continue
            if not graph.copy_start_targets[target_index] or target_index >= len(contexts):
                continue
            row = row_by_node.get(node_offset + local_node)
            if row is not None:
                context_ids[row] = contexts[target_index]
        node_offset += graph.node_ids.numel()
    return context_ids


def _apply_copy_pointer(
    model: RelationalGraphPredictor,
    prediction_features: Tensor,
    masked: Tensor,
    logits: Tensor,
    graphs: Sequence[TensorGraph],
) -> Tensor:
    heads = _copy_pointer_heads(model)
    if heads is None:
        return logits
    start_head, continuation_head, context_head = heads
    row_by_node = {
        int(node): row for row, node in enumerate(masked.detach().cpu().tolist())
    }
    parts: dict[bool, tuple[list[Tensor], list[Tensor], list[Tensor]]] = {
        True: ([], [], []),
        False: ([], [], []),
    }
    node_offset = 0
    max_slots = start_head.out_features
    for graph in graphs:
        for target_index, local_node in enumerate(graph.target_nodes):
            row = row_by_node.get(node_offset + local_node)
            if row is None:
                continue
            is_start = (
                target_index < len(graph.copy_start_targets)
                and graph.copy_start_targets[target_index]
            )
            pairs = [
                (slot, token) for slot, token in _copy_candidate_pairs(graph, target_index)
                if slot < max_slots
            ]
            if not pairs:
                continue
            row_parts, slot_parts, token_parts = parts[is_start]
            row_parts.append(torch.full(
                (len(pairs),), row, device=logits.device, dtype=torch.long,
            ))
            slot_parts.append(torch.tensor(
                [slot for slot, _token in pairs],
                device=logits.device, dtype=torch.long,
            ))
            token_parts.append(torch.tensor(
                [token for _slot, token in pairs],
                device=logits.device, dtype=torch.long,
            ))
        node_offset += graph.node_ids.numel()
    if not parts[True][0] and not parts[False][0]:
        return logits
    scores_by_mode: dict[bool, Tensor] = {}
    if parts[True][0]:
        start_scores = start_head(prediction_features)
        if context_head is not None:
            context_ids = _copy_context_ids(masked, graphs, row_by_node, logits.device)
            start_scores = start_scores + context_head(context_ids) * COPY_CONTEXT_LOGIT_SCALE
        scores_by_mode[True] = start_scores
    if parts[False][0]:
        scores_by_mode[False] = continuation_head(prediction_features)
    result = logits
    for is_start in (True, False):
        row_parts, slot_parts, token_parts = parts[is_start]
        if not row_parts:
            continue
        rows = torch.cat(row_parts)
        slots = torch.cat(slot_parts)
        columns = torch.cat(token_parts)
        slot_scores = scores_by_mode[is_start][rows, slots]
        # Several source occurrences can emit the same token; keep the best
        # occurrence instead of summing their scores into one vocabulary entry.
        keys = rows * result.shape[1] + columns
        unique_keys, inverse = torch.unique(keys, return_inverse=True)
        grouped = slot_scores.new_full(
            (unique_keys.numel(),), -torch.inf,
        )
        grouped = grouped.scatter_reduce(0, inverse, slot_scores, reduce="amax")
        result = result.index_put(
            (
                torch.div(unique_keys, result.shape[1], rounding_mode="floor"),
                unique_keys % result.shape[1],
            ),
            grouped.to(result.dtype),
            accumulate=True,
        )
    return result


def _copy_pointer_loss(
    model: RelationalGraphPredictor,
    prediction_features: Tensor,
    masked: Tensor,
    graphs: Sequence[TensorGraph],
    targets: Tensor,
) -> Tensor:
    heads = _copy_pointer_heads(model)
    if heads is None:
        return prediction_features.new_zeros(())
    start_head, continuation_head, context_head = heads
    row_by_node = {
        int(node): row for row, node in enumerate(masked.detach().cpu().tolist())
    }
    start_scores = start_head(prediction_features)
    if context_head is not None:
        context_ids = _copy_context_ids(
            masked, graphs, row_by_node, prediction_features.device,
        )
        start_scores = start_scores + context_head(context_ids) * COPY_CONTEXT_LOGIT_SCALE
    continuation_scores = continuation_head(prediction_features)
    losses: list[Tensor] = []
    node_offset = 0
    max_slots = start_head.out_features
    for graph in graphs:
        for target_index, local_node in enumerate(graph.target_nodes):
            row = row_by_node.get(node_offset + local_node)
            if row is None:
                continue
            is_start = (
                target_index < len(graph.copy_start_targets)
                and graph.copy_start_targets[target_index]
            )
            pairs = [
                (slot, token) for slot, token in _copy_candidate_pairs(graph, target_index)
                if slot < max_slots
            ]
            if not pairs:
                continue
            slots = torch.tensor(
                [slot for slot, _token in pairs],
                device=prediction_features.device, dtype=torch.long,
            )
            tokens = torch.tensor(
                [token for _slot, token in pairs],
                device=prediction_features.device, dtype=torch.long,
            )
            all_slot_scores = start_scores if is_start else continuation_scores
            slot_scores = all_slot_scores[row, slots]
            unique_ids, inverse = torch.unique(tokens, sorted=False, return_inverse=True)
            target_index_by_token = {
                int(token): index for index, token in enumerate(unique_ids.tolist())
            }
            candidate_scores = slot_scores.new_full(
                (unique_ids.numel(),), -torch.inf,
            )
            candidate_scores = candidate_scores.scatter_reduce(
                0, inverse, slot_scores, reduce="amax",
            )
            # A zero score is the do-not-copy option.  Training this
            # auxiliary pointer objective directly teaches both the slot
            # choice and when no source identifier should be copied.
            pointer_logits = torch.cat([
                candidate_scores,
                candidate_scores.new_zeros((1,)),
            ])
            gold = int(targets[row])
            label = target_index_by_token.get(gold, unique_ids.numel())
            losses.append(F.cross_entropy(
                pointer_logits.float().unsqueeze(0),
                torch.tensor([label], device=prediction_features.device),
            ))
        node_offset += graph.node_ids.numel()
    if not losses:
        return prediction_features.new_zeros(())
    return torch.stack(losses).mean()


def _memory_keep_loss(
    model: RelationalGraphPredictor,
    features: Tensor,
    masked: Tensor,
    graphs: Sequence[TensorGraph],
) -> Tensor:
    head = getattr(model, "memory_write_head", None)
    if not isinstance(head, torch.nn.Module):
        return features.new_zeros(())
    targets: list[bool] = []
    for graph in graphs:
        keep = graph.memory_keep_targets
        if len(keep) != len(graph.target_nodes):
            keep = (False,) * len(graph.target_nodes)
        targets.extend(keep)
    if not targets:
        return features.new_zeros(())
    scores = head(features[masked]).squeeze(-1)
    labels = torch.tensor(targets, dtype=torch.float32, device=scores.device)
    return F.binary_cross_entropy_with_logits(scores.float(), labels)


@dataclass(frozen=True)
class DecodedQA:
    logits: Tensor
    scores: Tensor | None = None
    labels: Tensor | None = None
    memory_scores: Tensor | None = None


@dataclass(frozen=True)
class EvaluationResult:
    loss: float
    accuracy: float
    diagnostics: dict[str, Any]


def _decode_qa(
    model: RelationalGraphPredictor, features: Tensor, masked: Tensor,
    graphs: Sequence[TensorGraph], *, last_only: bool = False,
) -> DecodedQA:
    prediction_features = features[masked]
    memory_head = getattr(model, "memory_write_head", None)
    memory_scores = (
        None if not isinstance(memory_head, torch.nn.Module)
        else memory_head(prediction_features).squeeze(-1)
    )
    if model.answer_projection is None:
        logits = _apply_copy_pointer(
            model, prediction_features, masked,
            model.output_projection(prediction_features), graphs,
        )
        return DecodedQA(logits=logits, memory_scores=memory_scores)
    candidates, slots, groups, labels = [], [], [], []
    node_offset = slot_offset = 0
    for graph in graphs:
        slot_count = 1 if last_only else len(graph.target_nodes)
        if graph.candidate_nodes:
            groups.extend([len(candidates)] * slot_count)
            slots.extend(range(slot_offset, slot_offset + slot_count))
            candidates.append([node + node_offset for node in graph.candidate_nodes])
            labels.append(graph.candidate_target)
        node_offset += graph.node_ids.numel()
        slot_offset += slot_count
    if not candidates:
        logits = _apply_copy_pointer(
            model, prediction_features, masked,
            model.output_projection(prediction_features), graphs,
        )
        return DecodedQA(logits=logits, memory_scores=memory_scores)
    device = features.device
    logits, scores = model.decode_answers(
        features, masked, torch.tensor(candidates, device=device),
        torch.tensor(slots, device=device), torch.tensor(groups, device=device),
    )
    logits = _apply_copy_pointer(
        model, prediction_features, masked, logits, graphs,
    )
    return DecodedQA(
        logits=logits,
        scores=scores,
        labels=torch.tensor(labels, device=device),
        memory_scores=memory_scores,
    )


def _evaluate(
    model: RelationalGraphPredictor,
    graphs: list[tuple[str, TensorGraph]],
    mask_id: int,
    device: torch.device,
    unknown_id: int,
    candidate_objective: str,
    autocast_dtype: torch.dtype | None = None,
) -> EvaluationResult:
    model.eval()
    loss_sum = 0.0
    loss_weight_sum = 0.0
    correct = 0
    target_count = 0
    workload_totals = {name: [0.0, 0.0, 0, 0] for name in WORKLOADS}
    category_totals: dict[str, list[float | int]] = defaultdict(lambda: [0.0, 0.0, 0, 0])
    vocabulary_totals: dict[str, list[float | int]] = defaultdict(lambda: [0.0, 0])
    parent_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    relation_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    high_loss_nodes: list[dict[str, Any]] = []
    candidate_count = candidate_correct = 0
    candidate_loss = 0.0
    candidate_cross_entropy = 0.0

    with torch.no_grad():
        for workload, graph in graphs:
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = torch.tensor(graph.target_nodes, dtype=torch.long, device=device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            with torch.autocast(
                device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None,
            ):
                features = model.encode(inputs, edge_index, edge_weights)
                decoded = _decode_qa(model, features, masked, [graph])
            if decoded.scores is not None and graph.candidate_target >= 0:
                candidate_count += 1
                candidate_correct += int(
                    decoded.scores.argmax(dim=-1).eq(decoded.labels).sum()
                )
                candidate_loss += _candidate_loss(
                    decoded.scores, decoded.labels, candidate_objective,
                ).item()
                candidate_cross_entropy += F.cross_entropy(
                    decoded.scores.float(), decoded.labels,
                ).item()
            logits = decoded.logits.float()
            targets = node_ids[masked]
            losses = F.cross_entropy(logits, targets, reduction="none")
            predictions = logits.argmax(dim=-1)
            target_weights = torch.tensor(graph.target_weights, device=device)
            graph_loss = (losses * target_weights).sum().item()
            graph_weight = target_weights.sum().item()
            graph_correct = (predictions == targets).sum().item()
            count = targets.numel()
            loss_sum += graph_loss
            loss_weight_sum += graph_weight
            correct += graph_correct
            target_count += count
            totals = workload_totals[workload]
            totals[0] += graph_loss
            totals[1] += graph_weight
            totals[2] += count
            totals[3] += graph_correct

            for node_index, target_id, loss, weight, category, is_correct in zip(
                graph.target_nodes, graph.node_ids[list(graph.target_nodes)].tolist(),
                losses.cpu().tolist(), graph.target_weights, graph.target_categories,
                (predictions == targets).cpu().tolist(), strict=True,
            ):
                category_total = category_totals[category]
                category_total[0] += loss * weight
                category_total[1] += weight
                category_total[2] += 1
                category_total[3] += int(is_correct)
                coverage = "out_of_vocabulary" if target_id == unknown_id else "in_vocabulary"
                vocabulary_totals[coverage][0] += loss
                vocabulary_totals[coverage][1] += 1
                parent = graph.parent_rules[node_index]
                parent_totals[parent][0] += loss
                parent_totals[parent][1] += 1
                incident = graph.incident_relations[node_index]
                for relation in incident:
                    relation_totals[relation][0] += loss
                    relation_totals[relation][1] += 1
                high_loss_nodes.append(
                    {
                        "source": graph.source,
                        "node": graph.labels[node_index],
                        "parent_rule": parent,
                        "relations": list(incident),
                        "loss": loss,
                        "loss_weight": weight,
                        "category": category,
                    }
                )

    if target_count == 0:
        raise ValueError("validation set contains no nodes to evaluate")
    high_loss_nodes.sort(key=lambda item: item["loss"], reverse=True)

    def summarize(groups: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
        return {
            name: {"count": int(values[1]), "mean_loss": values[0] / values[1]}
            for name, values in sorted(groups.items())
        }

    diagnostics = {
        "candidate_readout": {
            "count": candidate_count,
            "objective": candidate_objective,
            "accuracy": candidate_correct / candidate_count if candidate_count else None,
            "loss": candidate_loss / candidate_count if candidate_count else None,
            "cross_entropy": candidate_cross_entropy / candidate_count if candidate_count else None,
        },
        "by_workload": {
            name: {
                "loss": total / weight if weight else None,
                "targets": count,
                "accuracy": correct / count if count else None,
            }
            for name, (total, weight, count, correct) in workload_totals.items()
        },
        "by_target_category": {
            name: {
                "count": count,
                "loss_weight": weight,
                "loss": total / weight,
                "accuracy": category_correct / count,
            }
            for name, (total, weight, count, category_correct) in sorted(category_totals.items())
        },
        "by_target_vocabulary": {
            name: {"count": count, "mean_loss": total / count}
            for name, (total, count) in vocabulary_totals.items()
        },
        "by_parent_rule": summarize(parent_totals),
        "by_relation": summarize(relation_totals),
        "highest_loss_nodes": high_loss_nodes[:20],
    }
    return EvaluationResult(
        loss=loss_sum / loss_weight_sum,
        accuracy=correct / target_count,
        diagnostics=diagnostics,
    )


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return result


def _probability(value: str) -> float:
    result = float(value)
    if not 0.0 < result < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return result


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a relational graph model to complete JSONL answers."
    )
    parser.add_argument("--config", type=Path, help="JSON file overriding the default training configuration")
    parser.add_argument("--resume", action="store_true", help="continue from the latest training snapshot")
    parser.add_argument("--base-checkpoint", type=Path, help="initialize weights from an existing checkpoint")
    parser.add_argument("--output", type=Path, help="override the output checkpoint path")
    parser.add_argument("--epochs", type=_positive_int)
    parser.add_argument("--hidden-dim", type=_positive_int)
    parser.add_argument("--layers", type=_positive_int)
    parser.add_argument("--relation-bases", type=_positive_int)
    parser.add_argument("--answer-history-width", type=_positive_int)
    parser.add_argument("--answer-memory-slots", type=_nonnegative_int)
    parser.add_argument("--pause-tokens", type=_nonnegative_int)
    parser.add_argument("--max-generated-tokens", type=_positive_int)
    parser.add_argument("--num-alternatives", type=_positive_int)
    parser.add_argument("--beam-width", type=_positive_int)
    parser.add_argument("--grpo-data", type=Path)
    parser.add_argument("--ffn-multiplier", type=_positive_int)
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--checkpoint-interval-seconds", type=_positive_int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--adamw-learning-rate", type=float)
    parser.add_argument("--muon-learning-rate", type=float)
    parser.add_argument("--optimizer", choices=("adamw", "muon"))
    parser.add_argument("--validation-fraction", type=_probability, default=0.2)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument(
        "--max-nonfinite-streak", type=_positive_int, default=50, metavar="N",
        help="abort training after N consecutive non-finite losses (default: 50)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="parse and count usable QA groups without training",
    )
    parser.add_argument(
        "--profile-steps", type=_positive_int, metavar="N",
        help="profile N training steps with torch.profiler (CPU and GPU activities), "
        "print the operator tables, export a Chrome trace, and exit",
    )
    args = parser.parse_args()
    if args.resume and args.check_data:
        parser.error("--resume and --check-data are mutually exclusive")
    project_dir = Path(__file__).resolve().parent
    default_config = project_dir / "configs" / "train-config.json"
    config = {}
    for config_path in (default_config, args.config):
        if config_path is None:
            continue
        try:
            values = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"could not read {config_path}: {exc}")
        if not isinstance(values, dict):
            parser.error(f"{config_path} must contain a JSON object")
        config.update(values)
    config_path = args.config or default_config
    device = config.get("device")
    if device not in ("auto", "cpu", "cuda"):
        parser.error(f"{config_path}: device must be auto, cpu, or cuda")
    args.device = device
    precision = config["precision"]
    if precision not in ("float32", "float16", "bfloat16"):
        parser.error(f"{config_path}: precision must be float32, float16, or bfloat16")
    args.precision = precision
    skip_unparseable = config.get("skip_unparseable")
    if not isinstance(skip_unparseable, bool):
        parser.error(f"{config_path}: skip_unparseable must be a boolean")
    args.skip_unparseable = skip_unparseable
    patience = config["patience"]
    if patience is not None and (type(patience) is not int or patience <= 0):
        parser.error(f"{config_path}: patience must be null or a positive integer")
    args.patience = patience
    args.candidate_loss_weight = config["candidate_loss_weight"]
    if (
        type(args.candidate_loss_weight) not in (int, float)
        or not math.isfinite(args.candidate_loss_weight)
        or args.candidate_loss_weight < 0
    ):
        parser.error(f"{config_path}: candidate_loss_weight must be a finite nonnegative number")
    args.candidate_objective = config.get("candidate_objective")
    if args.candidate_objective not in CANDIDATE_OBJECTIVES:
        parser.error(
            f"{config_path}: candidate_objective must be one of "
            + ", ".join(CANDIDATE_OBJECTIVES)
        )
    if args.candidate_objective == "grpo" and not args.candidate_loss_weight:
        parser.error(
            f"{config_path}: candidate_objective grpo requires a positive candidate_loss_weight"
        )
    args.checkpoint_activations_to_cpu = config["checkpoint_activations_to_cpu"]
    if type(args.checkpoint_activations_to_cpu) is not bool:
        parser.error(f"{config_path}: checkpoint_activations_to_cpu must be a boolean")
    for rate_name in ("adamw_learning_rate", "muon_learning_rate"):
        rate = config.get(rate_name)
        if (
            type(rate) not in (int, float)
            or not math.isfinite(rate)
            or rate <= 0
        ):
            parser.error(f"{config_path}: {rate_name} must be a finite positive number")
        if getattr(args, rate_name) is None:
            setattr(args, rate_name, float(rate))
    optimizer_name = config.get("optimizer", "adamw")
    if optimizer_name not in ("adamw", "muon"):
        parser.error(f"{config_path}: optimizer must be adamw or muon")
    if args.optimizer is None:
        args.optimizer = optimizer_name
    dropout = config.get("dropout")
    if (
        type(dropout) not in (int, float)
        or not math.isfinite(dropout)
        or not 0.0 <= dropout < 1.0
    ):
        parser.error(f"{config_path}: dropout must be a finite number in [0, 1)")
    if args.dropout is None:
        args.dropout = float(dropout)
    elif not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be a finite number in [0, 1)")
    for key in (
        "layers", "relation_bases", "answer_history_width", "max_generated_tokens",
        "ffn_multiplier", "hidden_dim", "epochs", "checkpoint_interval_seconds",
        "batch_size", "num_alternatives", "beam_width",
    ):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            parser.error(f"{config_path}: {key} must be a positive integer")
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.beam_width < args.num_alternatives:
        parser.error("beam_width must be at least num_alternatives")
    layer_loop = config.get("layer_loop")
    if layer_loop is None:
        args.layer_loop = None
    else:
        if (
            not isinstance(layer_loop, dict)
            or set(layer_loop) != {"start", "end", "passes"}
            or any(type(layer_loop[key]) is not int for key in ("start", "end", "passes"))
        ):
            parser.error(
                f"{config_path}: layer_loop must be null or an object with integer "
                "start, end, and passes"
            )
        if not 1 <= layer_loop["start"] <= layer_loop["end"] <= args.layers:
            parser.error(
                f"{config_path}: layer_loop must satisfy 1 <= start <= end <= layers "
                f"({args.layers})"
            )
        if layer_loop["passes"] <= 0:
            parser.error(f"{config_path}: layer_loop passes must be a positive integer")
        args.layer_loop = (layer_loop["start"], layer_loop["end"], layer_loop["passes"])
    layer_gates = config.get("layer_gates", False)
    if type(layer_gates) is not bool:
        parser.error(f"{config_path}: layer_gates must be a boolean")
    args.layer_gates = layer_gates
    answer_memory_slots = config.get("answer_memory_slots")
    if type(answer_memory_slots) is not int or answer_memory_slots < 0:
        parser.error(f"{config_path}: answer_memory_slots must be a nonnegative integer")
    if args.answer_memory_slots is None:
        args.answer_memory_slots = answer_memory_slots
    pause_tokens = config.get("pause_tokens")
    if type(pause_tokens) is not int or pause_tokens < 0:
        parser.error(f"{config_path}: pause_tokens must be a nonnegative integer")
    if args.pause_tokens is None:
        args.pause_tokens = pause_tokens
    excluded_dirs = config.get("excluded_dirs", [])
    if not isinstance(excluded_dirs, list) or any(
        not isinstance(path, str) or not path.strip() for path in excluded_dirs
    ):
        parser.error(f"{config_path}: excluded_dirs must be a list of directory paths")
    args.excluded_dirs = tuple((project_dir / path).resolve() for path in excluded_dirs)
    bpe_exclude = config.get("bpe_exclude", [])
    if not isinstance(bpe_exclude, list) or any(
        not isinstance(path, str) or not path.strip() for path in bpe_exclude
    ):
        parser.error(f"{config_path}: bpe_exclude must be a list of file paths")
    args.bpe_exclude = tuple((project_dir / path).resolve() for path in bpe_exclude)
    grpo_data = config.get("grpo_data")
    if grpo_data is not None and (not isinstance(grpo_data, str) or not grpo_data.strip()):
        parser.error(f"{config_path}: grpo_data must be a file path or null")
    if args.grpo_data is None and grpo_data is not None:
        args.grpo_data = project_dir / grpo_data
    data = config.get("data")
    if not isinstance(data, list) or not data or any(
        not isinstance(source, dict)
        or source.keys() != {"path", "priority", "split", "grammar"}
        or not isinstance(source["path"], str)
        or not source["path"].strip()
        or type(source["priority"]) is not int
        or source["split"] not in {"random", "train", "validation"}
        or source["grammar"] not in {"general", "logic", "physics"}
        for source in data
    ):
        parser.error(
            f"{config_path}: data must be a non-empty list of path/priority/split/grammar objects"
        )
    args.data = [project_dir / source["path"] for source in data]
    args.data_settings = tuple(
        ((project_dir / source["path"]).resolve(), source["priority"], source["split"], source["grammar"])
        for source in data
    )
    generators = config.get("epoch_generators", [])
    if not isinstance(generators, list) or any(
        not isinstance(source, dict)
        or source.keys() != {"name", "priority", "grammar", "variants"}
        or source["name"] not in EPOCH_GENERATORS
        or type(source["priority"]) is not int
        or source["grammar"] not in {"general", "logic", "physics"}
        or type(source["variants"]) is not int
        or source["variants"] <= 0
        for source in generators
    ):
        parser.error(
            f"{config_path}: epoch_generators must be a list of "
            "name/priority/grammar/variants objects"
        )
    args.epoch_generators = tuple(
        EpochGenerator(
            source["name"], source["priority"], source["grammar"], source["variants"],
        )
        for source in generators
    )
    extensions = config.get("data_extensions", [])
    if not isinstance(extensions, list) or any(
        not isinstance(suffix, str) or len(suffix) < 2 or not suffix.startswith(".")
        for suffix in extensions
    ):
        parser.error(f"{config_path}: data_extensions must be a list of suffixes starting with a dot")
    args.data_extensions = frozenset(extensions)
    output = config.get("output")
    if not isinstance(output, str) or not output.strip():
        parser.error(f"{config_path}: output must be a checkpoint path")
    output_override = args.output
    args.output = project_dir / (output_override if output_override is not None else output)
    base_checkpoint = config.get("base_checkpoint")
    if base_checkpoint is not None and (
        not isinstance(base_checkpoint, str) or not base_checkpoint.strip()
    ):
        parser.error(f"{config_path}: base_checkpoint must be a checkpoint path or null")
    if args.base_checkpoint is not None:
        args.base_checkpoint = project_dir / args.base_checkpoint
    elif base_checkpoint is not None:
        args.base_checkpoint = project_dir / base_checkpoint
    if args.base_checkpoint is not None and args.base_checkpoint.resolve() == args.output.resolve():
        parser.error("base_checkpoint and output must be different files")
    omitted_log = config.get("omitted_log")
    if omitted_log is not None and (not isinstance(omitted_log, str) or not omitted_log.strip()):
        parser.error(f"{config_path}: omitted_log must be a file path or null")
    args.omitted_log = project_dir / omitted_log if omitted_log is not None else None
    if output_override is not None and args.omitted_log is not None:
        args.omitted_log = args.output.with_name(f"{args.output.stem}-omitted.log")
    if args.omitted_log is not None and args.omitted_log.resolve() == args.output.resolve():
        parser.error(f"{config_path}: output and omitted_log must be different files")
    return args


def drain_parser_warnings(
    parser_warnings: list[dict[str, str]], context: str,
) -> None:
    for warning in take_parser_warnings():
        parser_warnings.append(warning)
        STDERR_LOGGER.warning(
            "parser warning [%s]: %s", context, warning["message"],
        )


def data_setting(
    path: Path,
    data_settings: Sequence[tuple[Path, int, str, str]],
) -> tuple[int, str]:
    matches = [
        (len(root.parts), priority, split, grammar)
        for root, priority, split, grammar in data_settings
        if path == root or path.is_relative_to(root)
    ]
    if not matches:
        raise ValueError(f"no data settings configured for {path}")
    _, priority, split, _ = max(matches)
    return priority, split


def write_diagnostics(
    diagnostics_path: Path,
    *,
    epoch: int,
    step: int,
    event: str,
    device: torch.device,
    gpu_memory_samples: list[dict[str, Any]],
    parser_warnings: Sequence[dict[str, str]],
    latest_validation: dict[str, Any] | None,
    best_diagnostics: dict[str, Any] | None,
    best_epoch: int,
    best_validation_accuracy: float,
    best_validation_loss: float,
) -> None:
    if device.type == "cuda":
        gpu_memory_samples.append({
            "epoch": epoch,
            "step": step,
            "event": event,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })
    report: dict[str, Any] = {
        "gpu_memory_samples": gpu_memory_samples,
        "parser_warnings": list(parser_warnings),
    }
    if latest_validation is not None:
        report["latest_validation"] = latest_validation
    if best_diagnostics is not None:
        report.update(
            best_epoch=best_epoch,
            validation_accuracy=best_validation_accuracy,
            validation_loss=best_validation_loss,
            **best_diagnostics,
        )
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=diagnostics_path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2)
            stream.write("\n")
            stream.close()
            temporary.replace(diagnostics_path)
        finally:
            temporary.unlink(missing_ok=True)


def checkpoint_payload(
    checkpoint_metadata: dict[str, Any],
    model: RelationalGraphPredictor,
    epoch: int,
    step: int,
    validation_loss: float | None,
    validation_accuracy: float | None,
) -> dict[str, Any]:
    return {
        **checkpoint_metadata,
        "model_state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "epoch": epoch,
        "step": step,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
    }


def save_snapshot(
    output: Path,
    checkpoint_metadata: dict[str, Any],
    model: RelationalGraphPredictor,
    device: torch.device,
    epoch: int,
    step: int,
    progress: dict[str, Any] | None,
    *,
    corpus_digest: str,
    latest_validation: dict[str, Any] | None,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    rng: random.Random,
    best_epoch: int,
    best_validation_accuracy: float,
    best_validation_loss: float,
    best_train_loss: float,
    best_diagnostics: dict[str, Any] | None,
    stale_epochs: int,
    gpu_memory_samples: list[dict[str, Any]],
    metric_rows: list[tuple[Any, ...]],
    training_started: float,
) -> Path:
    validation_loss = validation_accuracy = None
    if progress is None:
        if latest_validation is None:
            raise ValueError("latest validation is required for an epoch snapshot")
        validation_loss = latest_validation["loss"]
        validation_accuracy = latest_validation["accuracy"]
    path = _save_periodic_checkpoint(output, {
        **checkpoint_payload(
            checkpoint_metadata, model, epoch, step,
            validation_loss, validation_accuracy,
        ),
        "resume_format": 2,
        "corpus_digest": corpus_digest,
        "device_type": device.type,
        "epoch_progress": progress,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "shuffle_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "gpu_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_loss": best_validation_loss,
        "best_train_loss": best_train_loss,
        "best_diagnostics": best_diagnostics,
        "latest_validation": latest_validation,
        "stale_epochs": stale_epochs,
        "gpu_memory_samples": gpu_memory_samples,
        "metric_rows": metric_rows,
        "elapsed_seconds": monotonic() - training_started,
    })
    LOGGER.info("training snapshot: %s (epoch %d, step %d)", path, epoch, step)
    return path


def _configure_logging() -> None:
    formatter = logging.Formatter("%(message)s")
    for logger, stream in (
        (LOGGER, sys.stdout),
        (STDERR_LOGGER, sys.stderr),
    ):
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = logging.StreamHandler(stream)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def _expand_copy_head_state(
    model: RelationalGraphPredictor, state: dict[str, Any],
) -> dict[str, Any]:
    """Widen copy-head weights from a narrower base checkpoint.

    Leading rows (leading columns for the context embedding) keep the learned
    base weights; the new slots start at zero and learn during fine-tuning.
    Raises when the base is wider than the model or shapes otherwise clash.
    """
    expanded = dict(state)
    widened_any = False
    for name in ("copy_start_head", "copy_continuation_head"):
        head = getattr(model, name, None)
        if head is None:
            continue
        for suffix in ("weight", "bias"):
            key = f"{name}.{suffix}"
            old = state.get(key)
            new = getattr(head, suffix)
            if old is None or old.shape == new.shape:
                continue
            if (
                old.dim() != new.dim()
                or old.shape[1:] != new.shape[1:]
                or old.shape[0] > new.shape[0]
            ):
                raise ValueError(
                    f"incompatible copy head shape for {key}: "
                    f"{tuple(old.shape)} vs {tuple(new.shape)}"
                )
            widened = torch.zeros_like(new)
            widened[: old.shape[0]] = old
            expanded[key] = widened
            widened_any = True
    key = "copy_context_head.weight"
    old = state.get(key)
    if old is not None and model.copy_context_head is not None:
        new = model.copy_context_head.weight
        if old.shape != new.shape:
            if old.dim() != 2 or old.shape[0] != new.shape[0] or old.shape[1] > new.shape[1]:
                raise ValueError(
                    f"incompatible copy context head shape for {key}: "
                    f"{tuple(old.shape)} vs {tuple(new.shape)}"
                )
            widened = torch.zeros_like(new)
            widened[:, : old.shape[1]] = old
            expanded[key] = widened
            widened_any = True
    if widened_any and model.copy_start_head is not None:
        LOGGER.info(
            "expanded copy candidate heads to %d slots", model.copy_start_head.out_features,
        )
    return expanded


def initialize_base_weights(model: RelationalGraphPredictor, checkpoint: dict[str, Any]) -> None:
    state = checkpoint["model_state_dict"]
    if model.copy_start_head is not None:
        state = _expand_copy_head_state(model, state)
    base_has_candidates = bool(checkpoint["config"]["candidate_loss_weight"])
    if model.answer_projection is not None and not base_has_candidates:
        # A new auxiliary head may be trained on top of existing graph weights.
        # Zero feedback initially leaves the original token logits intact.
        expected = {"answer_projection.weight", "answer_projection.bias", "candidate_feedback.weight"}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if set(missing) != expected or unexpected:
            raise ValueError(f"incompatible candidate-head initialization: missing={missing}, unexpected={unexpected}")
        assert model.candidate_feedback is not None
        torch.nn.init.zeros_(model.candidate_feedback.weight)
        LOGGER.info("initialized a new candidate head with zero feedback into the token decoder")
    else:
        model.load_state_dict(state)


def build_optimizer(
    model: RelationalGraphPredictor, name: str,
    adamw_learning_rate: float, muon_learning_rate: float,
) -> torch.optim.Optimizer:
    pointer_parameters = []
    context_parameters = []
    hidden_matrices = []
    other_parameters = []
    for parameter_name, parameter in model.named_parameters():
        if parameter_name.startswith(("copy_start_head.", "copy_continuation_head.")):
            pointer_parameters.append(parameter)
        elif parameter_name.startswith("copy_context_head."):
            context_parameters.append(parameter)
        elif (
            name == "muon"
            and parameter_name.startswith("layers.")
            and parameter.ndim >= 2
            and not parameter_name.endswith(".relation_coefficients")
        ):
            hidden_matrices.append(parameter)
        else:
            other_parameters.append(parameter)

    parameter_groups = [
        {"params": parameters, "lr": adamw_learning_rate * multiplier, "lr_multiplier": multiplier}
        for parameters, multiplier in (
            (other_parameters, 1.0),
            (pointer_parameters, COPY_POINTER_LEARNING_RATE_MULTIPLIER),
            (context_parameters, COPY_CONTEXT_LEARNING_RATE_MULTIPLIER),
        )
    ]
    if name == "muon":
        for group in parameter_groups:
            group["use_muon"] = False
        parameter_groups.insert(0, {
            "params": hidden_matrices, "lr": muon_learning_rate,
            "lr_multiplier": 1.0, "use_muon": True,
        })
        return Muon(parameter_groups)
    return torch.optim.AdamW(parameter_groups)


def main() -> None:
    _configure_logging()
    args = _arguments()
    take_parser_warnings()
    parser_warnings: list[dict[str, str]] = []

    if not 0.0 <= args.min_improvement < 1.0:
        raise ValueError("--min-improvement must be in [0, 1)")
    if args.adamw_learning_rate <= 0.0 or args.muon_learning_rate <= 0.0:
        raise ValueError("--adamw-learning-rate and --muon-learning-rate must be positive")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA was requested but is not available; "
                "run ./install.sh to install a GPU-enabled PyTorch"
            )
        device = torch.device("cuda")
    elif args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    autocast_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(args.precision)
    if autocast_dtype is not None and device.type != "cuda" and not args.check_data:
        raise ValueError(
            f"{args.precision} training requires a CUDA or ROCm GPU; "
            "run ./install.sh to install a GPU-enabled PyTorch"
        )
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    resume_path = None
    if args.resume:
        snapshots = _resume_checkpoints(args.output)
        if not snapshots:
            raise SystemExit(
                f"No resumable checkpoint for {args.output}. "
                "Start a run with the updated trainer to save optimizer and progress state."
            )
        resume_path = snapshots[-1]

    if args.omitted_log is not None:
        args.omitted_log.parent.mkdir(parents=True, exist_ok=True)
    log_context = (
        args.omitted_log.open("w", encoding="utf-8")
        if args.omitted_log is not None else nullcontext()
    )
    with log_context as omitted_log:
        sources = _input_files(
            args.data, args.skip_unparseable, omitted_log,
            excluded_dirs=args.excluded_dirs, extensions=args.data_extensions,
        )
    jsonl_paths = [source.path for source in sources]
    train_only_paths = [path for path in jsonl_paths if data_setting(path, args.data_settings)[1] == "train"]
    validation_only_paths = [path for path in jsonl_paths if data_setting(path, args.data_settings)[1] == "validation"]
    regular_paths = [path for path in jsonl_paths if data_setting(path, args.data_settings)[1] == "random"]
    required_grammars = {root: grammar for root, _, _, grammar in args.data_settings}
    regular_groups = _qa_example_groups(regular_paths, show_progress=True, required_grammars=required_grammars)
    train_only_groups = _qa_example_groups(train_only_paths, show_progress=True, required_grammars=required_grammars)
    validation_only_groups = _qa_example_groups(validation_only_paths, show_progress=True, required_grammars=required_grammars)
    qa_groups = [*regular_groups, *train_only_groups, *validation_only_groups]
    preference_groups = _preference_groups(args.grpo_data)
    drain_parser_warnings(parser_warnings, "loading data")
    invalid_epochs = sorted({
        example.epoch
        for group in qa_groups
        for example in group
        if example.epoch >= args.epochs
    })
    if invalid_epochs:
        raise ValueError(
            f"QA epoch tags must be -1 or between 0 and {args.epochs - 1}; "
            f"found {invalid_epochs[:5]}"
        )
    corpus = sha256()
    corpus.update(b"qa")
    for group in qa_groups:
        corpus.update(json.dumps([asdict(example) for example in group]).encode())
    for generator in args.epoch_generators:
        corpus.update(asdict(generator).__repr__().encode())
    for group in preference_groups:
        corpus.update(json.dumps([
            {"example": asdict(candidate.example), "reward": candidate.reward}
            for candidate in group
        ]).encode())
    corpus_digest = corpus.hexdigest()
    STDERR_LOGGER.info("Loaded %d QA groups.", len(qa_groups))
    if args.check_data:
        graph_errors: list[str] = []
        for group in qa_groups:
            for example in group:
                try:
                    _text_answer_graph(
                        example.source, _qa_jsonl_record(example.context, example.question, ""),
                        complete_answer=False,
                        required_grammar=example.required_grammar,
                        answer_history_width=args.answer_history_width,
                    )
                except ParseError as exc:
                    graph_errors.append(f"{example.source}: {exc}")
        if graph_errors:
            details = "\n\n".join(graph_errors)
            raise ParseError(
                f"{len(graph_errors)} QA records failed graph validation:\n\n{details}"
            )
        drain_parser_warnings(parser_warnings, "check-data")
        LOGGER.info("%d", len(qa_groups))
        return
    if len(qa_groups) < 2:
        raise ValueError("at least two QA groups are required")
    if regular_groups:
        train_qa_groups, random_validation_groups = _split_graphs(
            regular_groups,
            args.validation_fraction,
            args.seed,
        )
    else:
        train_qa_groups, random_validation_groups = [], []
    train_qa_groups.extend(train_only_groups)
    validation_qa_groups = [*random_validation_groups, *validation_only_groups]
    if not train_qa_groups or not validation_qa_groups:
        raise ValueError("training and validation splits must both contain QA groups")
    tagged_validation = [
        example.source
        for group in validation_qa_groups
        for example in group
        if example.epoch != -1
    ]
    if tagged_validation:
        raise ValueError(
            "validation examples must use epoch -1 so validation remains fixed; "
            f"first tagged example: {tagged_validation[0]}"
        )
    base_checkpoint = None
    base_answer_tokens: list[int] = []
    if args.base_checkpoint is None:
        LOGGER.info("Phase 1/2: fitting byte-level BPE on training answers.")
        def bpe_answer(example: CompletionExample) -> bool:
            source = Path(example.source.rsplit(":", 1)[0]).resolve()
            return not any(
                source == excluded or source.is_relative_to(excluded)
                for excluded in args.bpe_exclude
            )
        tokenizer = ByteBPE.fit(
            example.answer
            for group in train_qa_groups
            for example in group
            if bpe_answer(example)
        )
        LOGGER.info(
            "Learned %d merges (%d tokens).",
            len(tokenizer.merges), len(tokenizer.pieces),
        )
    else:
        base_checkpoint = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
        if base_checkpoint.get("training_format") != TRAINING_FORMAT:
            raise ValueError(f"{args.base_checkpoint}: incompatible training format")
        if "trained_answer_tokens" not in base_checkpoint:
            raise ValueError(
                f"{args.base_checkpoint}: checkpoint has no trained answer token record; "
                "retrain it with the current trainer"
            )
        base_answer_tokens = base_checkpoint["trained_answer_tokens"]
        tokenizer = ByteBPE(base_checkpoint["bpe_merges"])
        LOGGER.info(
            "Phase 1/2: reusing %d BPE merges from %s.",
            len(tokenizer.merges), args.base_checkpoint,
        )
    generated_groups_cache: dict[
        tuple[EpochGenerator, int, int], list[list[CompletionExample]]
    ] = {}
    generated_answer_tokens = _generated_answer_tokens(
        args.epoch_generators, args.epochs, args.seed, tokenizer,
        generated_groups_cache, parser_warnings,
    )
    preference_answer_tokens = _answer_tokens(
        [[candidate.example for candidate in group] for group in preference_groups],
        tokenizer,
    )
    known_answer_tokens = (
        set(base_answer_tokens) | generated_answer_tokens | preference_answer_tokens
    )
    random_validation_groups = _relocate_uncovered_random_validation_groups(
        train_qa_groups, random_validation_groups, tokenizer, known_answer_tokens,
    )
    validation_qa_groups = [*random_validation_groups, *validation_only_groups]
    if not validation_qa_groups:
        raise ValueError("training and validation splits must both contain QA groups")
    _validate_validation_answer_vocabulary(
        train_qa_groups, validation_qa_groups, tokenizer, known_answer_tokens,
    )
    trained_answer_tokens = sorted(
        known_answer_tokens | _answer_tokens(train_qa_groups, tokenizer)
    )
    LOGGER.info(
        "Phase 2/2: building grammar graphs with the fitted tokenizer and training the model."
    )

    def build_graphs(groups: list[list[CompletionExample]], label: str) -> list[ParsedGraph]:
        examples = [example for group in groups for example in group]
        graphs = [
            graph
            for example in _preprocessing_progress(examples, label)
            for graph in example.graphs(
                tokenizer, answer_history_width=args.answer_history_width,
                answer_memory_slots=args.answer_memory_slots,
                pause_tokens=args.pause_tokens,
            )
        ]
        drain_parser_warnings(parser_warnings, label)
        return graphs

    initial_train_groups = [
        [example for example in group if example.epoch in {-1, 0}]
        for group in train_qa_groups
    ]
    initial_train_groups = [group for group in initial_train_groups if group]
    train_qa_graphs = build_graphs(initial_train_groups, "Building epoch 0 training QA graphs")
    validation_qa_graphs = build_graphs(validation_qa_groups, "Building validation QA graphs")
    validation_graphs = validation_qa_graphs
    if not validation_graphs:
        raise ValueError("the training split requires at least one validation group")
    train_graphs = train_qa_graphs

    if base_checkpoint is None:
        graph_labels = {label for graph in train_graphs for label in graph.labels}
        labels = sorted(
            graph_labels
            | set(PHYSICS_LABELS)
            | set(PROSE_LABELS)
            | {
                f"{ANSWER_TOKEN_PREFIX}{tokenizer.token_label(token)}"
                for token in range(len(tokenizer.pieces))
            }
            | {f"grammar_relation:{relation}" for relation in TREE_SITTER_RELATION_NAMES}
        )
        label_to_id = {label: index for index, label in enumerate([UNKNOWN_LABEL, MASK_LABEL, *labels])}
        relation_names = {
            name
            for graph in train_graphs + validation_graphs
            for name, _, _, _ in graph.edges
        }
        relation_to_id = {
            name: index
            for index, name in enumerate([
                UNKNOWN_RELATION,
                *sorted(
                    relation_names
                    | set(PHYSICS_RELATIONS)
                    | set(PROSE_RELATIONS)
                    | set(ROTARY_RELATIONS)
                    | ({ANSWER_MEMORY_RELATION} if args.answer_memory_slots else set())
                ),
            ])
        }
    else:
        label_to_id = base_checkpoint["vocabulary"]
        relation_to_id = base_checkpoint["relations"]
        base_config = base_checkpoint["config"]
        if args.relation_bases != base_config["relation_bases"]:
            raise ValueError("base checkpoint and training configuration must have the same relation_bases")
        if not args.candidate_loss_weight and base_config["candidate_loss_weight"]:
            raise ValueError("cannot disable the candidate head when initializing from a checkpoint that has one")
        if args.answer_memory_slots != base_config["answer_memory_slots"]:
            raise ValueError("base checkpoint and training configuration must have the same answer_memory_slots")
        if args.pause_tokens != base_config["pause_tokens"]:
            raise ValueError("base checkpoint and training configuration must have the same pause_tokens")
        base_layer_loop = base_config.get("layer_loop")
        if args.layer_loop != (tuple(base_layer_loop) if base_layer_loop is not None else None):
            raise ValueError("base checkpoint and training configuration must have the same layer_loop")
        if args.layer_gates != bool(base_config.get("layer_gates")):
            raise ValueError("base checkpoint and training configuration must have the same layer_gates")
        args.hidden_dim = base_config["hidden_dim"]
        args.layers = base_config["layers"]
        args.ffn_multiplier = base_config["ffn_multiplier"]
    initial_train_graph_tensors = _tensorize_graphs(
        train_qa_graphs, label_to_id, relation_to_id,
    )
    cached_train_tensors: dict[str, list[TensorGraph]] = defaultdict(list)
    for graph in initial_train_graph_tensors:
        cached_train_tensors[graph.source].append(graph)
    del initial_train_graph_tensors, train_qa_graphs, train_graphs
    validation_graph_tensors = _tensorize_graphs(validation_graphs, label_to_id, relation_to_id)
    validation_tensors = [("qa", graph) for graph in validation_graph_tensors]
    preference_tensors: list[list[tuple[list[TensorGraph], float]]] = []
    for group_index, group in enumerate(preference_groups, 1):
        tensor_group = []
        for candidate in group:
            graphs = build_graphs(
                [[candidate.example]],
                f"Building GRPO group {group_index}",
            )
            tensor_group.append((
                _tensorize_graphs(graphs, label_to_id, relation_to_id),
                candidate.reward,
            ))
        preference_tensors.append(tensor_group)

    model = RelationalGraphPredictor(
        vocab_size=len(label_to_id),
        hidden_dim=args.hidden_dim,
        num_relations=len(relation_to_id),
        num_layers=args.layers,
        dropout=args.dropout,
        qa_enabled=bool(args.candidate_loss_weight),
        rotary_relation_ids=[
            relation_to_id[name]
            for name in (*ROTARY_RELATIONS, *(
                (ANSWER_MEMORY_RELATION,) if args.answer_memory_slots else ()
            ))
            if name in relation_to_id
        ],
        relation_bases=args.relation_bases,
        ffn_multiplier=args.ffn_multiplier,
        checkpoint_activations_to_cpu=args.checkpoint_activations_to_cpu,
        layer_loop=args.layer_loop,
        layer_gates=args.layer_gates,
    ).to(device)
    if base_checkpoint is not None:
        initialize_base_weights(model, base_checkpoint)
        LOGGER.info("initialized model weights from %s", args.base_checkpoint)
    if args.layer_gates and args.checkpoint_activations_to_cpu:
        LOGGER.warning(
            "layer_gates retains every step residual for gating, so "
            "checkpoint_activations_to_cpu cannot offload them",
        )
    model_metrics = _model_metric_values(model, args)
    optimizer = build_optimizer(
        model, args.optimizer, args.adamw_learning_rate, args.muon_learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "float16")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    def current_learning_rates() -> tuple[float, float | None]:
        """Current lr of the base AdamW group and of the muon group, if any.

        Reads the groups at call time so resumed snapshots (which replace the
        parameter group dicts) are reflected.
        """
        adamw_rate: float | None = None
        muon_rate: float | None = None
        for group in optimizer.param_groups:
            if group.get("use_muon"):
                muon_rate = group["lr"]
            elif adamw_rate is None and group.get("lr_multiplier") == 1.0:
                adamw_rate = group["lr"]
        if adamw_rate is None:
            raise ValueError("optimizer has no base AdamW parameter group")
        return adamw_rate, muon_rate

    mask_id = label_to_id[MASK_LABEL]
    rng = random.Random(args.seed)
    best_validation_accuracy = -1.0
    best_validation_loss = float("inf")
    best_train_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    best_diagnostics: dict[str, Any] | None = None
    latest_validation: dict[str, Any] | None = None
    diagnostics_path = args.output.with_name(f"{args.output.stem}.diagnostics.json")
    gpu_memory_samples: list[dict[str, Any]] = []

    LOGGER.info(
        "training on %s with %s precision, validating %d QA graphs; "
        "vocab=%d, relations=%d",
        device, args.precision, len(validation_tensors),
        len(label_to_id), len(relation_to_id),
    )
    metrics_path = args.output.with_suffix(".metrics.csv")
    checkpoint_metadata = {
        "training_format": TRAINING_FORMAT,
        "bpe_merges": [list(pair) for pair in tokenizer.merges],
        "vocabulary": label_to_id,
        "relations": relation_to_id,
        "trained_answer_tokens": trained_answer_tokens,
        "config": {
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "layer_loop": list(args.layer_loop) if args.layer_loop is not None else None,
            "layer_gates": args.layer_gates,
            "epochs": args.epochs,
            "checkpoint_interval_seconds": args.checkpoint_interval_seconds,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "relation_bases": args.relation_bases,
            "answer_history_width": args.answer_history_width,
            "answer_memory_slots": args.answer_memory_slots,
            "pause_tokens": args.pause_tokens,
            "max_generated_tokens": args.max_generated_tokens,
            "num_alternatives": args.num_alternatives,
            "beam_width": args.beam_width,
            "ffn_multiplier": args.ffn_multiplier,
            "candidate_loss_weight": args.candidate_loss_weight,
            "candidate_objective": args.candidate_objective,
            "precision": args.precision,
            "adamw_learning_rate": args.adamw_learning_rate,
            "muon_learning_rate": args.muon_learning_rate,
            "optimizer": args.optimizer,
            "validation_fraction": args.validation_fraction,
            "patience": args.patience,
            "min_improvement": args.min_improvement,
            "max_nonfinite_streak": args.max_nonfinite_streak,
            "seed": args.seed,
            "epoch_generators": [asdict(generator) for generator in args.epoch_generators],
            "grpo_data": str(args.grpo_data) if args.grpo_data is not None else None,
        },
    }

    start_epoch = 1
    resume_progress = None
    elapsed_before_resume = 0.0
    metric_rows = []
    if resume_path is not None:
        snapshot = torch.load(resume_path, map_location="cpu", weights_only=True)
        if snapshot.get("resume_format") != 2:
            raise SystemExit(f"Unsupported resume checkpoint: {resume_path}")
        allowed_changes = {"epochs", "patience", "checkpoint_interval_seconds"}
        if snapshot["training_format"] != checkpoint_metadata["training_format"]:
            raise SystemExit(
                "Cannot resume a checkpoint trained with a different graph format; "
                "start a fresh training run."
            )
        if (
            snapshot["corpus_digest"] != corpus_digest
            or snapshot["device_type"] != device.type
            or any(snapshot[key] != checkpoint_metadata[key]
                   for key in ("bpe_merges", "vocabulary", "relations",
                               "trained_answer_tokens"))
            or any(snapshot["config"].get(key) != value
                   for key, value in checkpoint_metadata["config"].items()
                   if key not in allowed_changes)
        ):
            raise SystemExit("Cannot resume with a changed corpus, device type, or training configuration.")
        resume_progress = snapshot["epoch_progress"]
        start_epoch = snapshot["epoch"] + (resume_progress is None)
        if start_epoch > args.epochs:
            raise SystemExit(f"Checkpoint already completed epoch {snapshot['epoch']}. Increase the epoch limit.")
        model.load_state_dict(snapshot["model_state_dict"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        scaler.load_state_dict(snapshot["scaler"])
        rng.setstate(snapshot["shuffle_rng"])
        torch.set_rng_state(snapshot["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["gpu_rng"], device)
        best_epoch = snapshot["best_epoch"]
        best_validation_accuracy = snapshot["best_validation_accuracy"]
        best_validation_loss = snapshot["best_validation_loss"]
        best_train_loss = snapshot["best_train_loss"]
        best_diagnostics = snapshot["best_diagnostics"]
        latest_validation = snapshot["latest_validation"]
        stale_epochs = snapshot["stale_epochs"]
        gpu_memory_samples = snapshot["gpu_memory_samples"]
        metric_rows = snapshot["metric_rows"]
        elapsed_before_resume = snapshot["elapsed_seconds"]
        LOGGER.info("resuming %s at epoch %d", resume_path, start_epoch)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(METRIC_COLUMNS)
        writer.writerows(metric_rows)
    LOGGER.info("training metrics: %s", metrics_path)
    config_path = args.output.with_suffix(".config.json")
    config_path.write_text(json.dumps({
        **checkpoint_metadata["config"],
        "metrics": metrics_path.name,
    }, indent=2) + "\n", encoding="utf-8")

    training_started = monotonic() - elapsed_before_resume
    next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

    def source_priority(item: tuple[str, TensorGraph]) -> int:
        raw_source = item[1].source
        if raw_source.startswith("generated:"):
            name = raw_source.split(":", 2)[1]
            for generator in args.epoch_generators:
                if generator.name == name:
                    return generator.priority
            raise ValueError(f"no generator priority configured for {raw_source}")
        source = Path(raw_source.rsplit(":", 1)[0])
        matches = [
            (len(root.parts), priority)
            for root, priority, _, _ in args.data_settings
            if source == root or source.is_relative_to(root)
        ]
        if not matches:
            raise ValueError(f"no data priority configured for {source}")
        return max(matches)[1]

    priority_levels = sorted({
        *{data_setting(path, args.data_settings)[0] for path in [*regular_paths, *train_only_paths]},
        *{generator.priority for generator in args.epoch_generators},
    }, reverse=True)

    def stage_for_epoch(epoch: int) -> int:
        return min(
            (epoch - 1) * len(priority_levels) // args.epochs,
            len(priority_levels) - 1,
        )

    previous_curriculum_stage = None if start_epoch == 1 else stage_for_epoch(start_epoch - 1)
    nonfinite_breaker = NonfiniteStreakBreaker(args.max_nonfinite_streak)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = monotonic()
        adamw_learning_rate, muon_learning_rate = current_learning_rates()
        model.train()
        static_train_groups = [
            [example for example in group if example.epoch in {-1, epoch - 1}]
            for group in train_qa_groups
        ]
        static_train_groups = [group for group in static_train_groups if group]
        generated_train_groups: list[list[CompletionExample]] = []
        for generator in args.epoch_generators:
            generated_train_groups.extend(
                _generated_example_groups(generator, epoch, args.seed, generated_groups_cache)
            )
        if args.epoch_generators:
            drain_parser_warnings(
                parser_warnings, f"epoch {epoch} generated data",
            )
        active_train_examples = [
            example
            for group in (*static_train_groups, *generated_train_groups)
            for example in group
        ]
        epoch_tensors_by_source: dict[str, list[TensorGraph]] = defaultdict(list)

        def build_uncached(
            examples: list[CompletionExample], label: str, *, cache: bool,
        ) -> None:
            uncached = [
                example
                for example in examples
                if example.source not in cached_train_tensors
            ]
            if not uncached:
                return
            graphs = build_graphs([[example] for example in uncached], label)
            by_source: dict[str, list[TensorGraph]] = defaultdict(list)
            for graph in _tensorize_graphs(graphs, label_to_id, relation_to_id):
                by_source[graph.source].append(graph)
            epoch_tensors_by_source.update(by_source)
            if cache:
                for example in uncached:
                    cached_train_tensors[example.source] = by_source[example.source]

        build_uncached(
            [example for group in static_train_groups for example in group],
            f"Building epoch {epoch - 1} training QA graphs",
            cache=True,
        )
        build_uncached(
            [example for group in generated_train_groups for example in group],
            f"Building epoch {epoch} generated QA graphs",
            cache=False,
        )
        train_qa_tensors = [
            ("qa", graph)
            for example in active_train_examples
            for graph in (
                cached_train_tensors.get(example.source)
                or epoch_tensors_by_source[example.source]
            )
        ]
        train_loss_sums = {name: torch.zeros((), device=device) for name in WORKLOADS}
        train_weight_sums = dict.fromkeys(WORKLOADS, 0.0)
        train_target_counts = dict.fromkeys(WORKLOADS, 0)
        skipped_nonfinite = 0
        step = 0
        if resume_progress is not None:
            rng.setstate(resume_progress["epoch_shuffle_rng"])
            step = resume_progress["step"]
            train_target_counts = resume_progress["target_counts"]
            train_weight_sums = resume_progress["weight_sums"]
            train_loss_sums = {
                name: torch.tensor(total, device=device)
                for name, total in resume_progress["loss_sums"].items()
            }
            epoch_started -= resume_progress["elapsed_seconds"]
            resume_progress = None
        last_row_loss_sums = {name: value.item() for name, value in train_loss_sums.items()}
        last_row_weight_sums = dict(train_weight_sums)
        epoch_shuffle_rng = rng.getstate()

        curriculum_stage = stage_for_epoch(epoch)
        if previous_curriculum_stage is not None and curriculum_stage != previous_curriculum_stage:
            for parameter_group in optimizer.param_groups:
                base_rate = (
                    args.muon_learning_rate
                    if parameter_group.get("use_muon")
                    else args.adamw_learning_rate
                )
                parameter_group["lr"] = base_rate * parameter_group["lr_multiplier"]
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2,
            )
            best_validation_accuracy = -1.0
            best_validation_loss = float("inf")
            best_train_loss = float("inf")
            best_epoch = 0
            stale_epochs = 0
            best_diagnostics = None
            adamw_learning_rate, muon_learning_rate = current_learning_rates()
        previous_curriculum_stage = curriculum_stage
        minimum_priority = priority_levels[curriculum_stage]
        shuffled_graphs = [
            item for item in train_qa_tensors if source_priority(item) >= minimum_priority
        ]
        if not shuffled_graphs:
            raise ValueError(f"epoch {epoch - 1} has no active training QA graphs")
        LOGGER.info("epoch=%d training %d QA graphs", epoch, len(shuffled_graphs))
        rng.shuffle(shuffled_graphs)
        batches = range(step * args.batch_size, len(shuffled_graphs), args.batch_size)
        profiler = None
        profiled_steps = 0
        loop_steps = 0
        profile_wall_start = 0.0
        for batch_step, start in enumerate(batches, step + 1):
            step = batch_step
            loop_steps += 1
            if args.profile_steps is not None and loop_steps == 3 and profiler is None:
                # Two warmup steps first: autocast, cuDNN/ROCm autotuning, and
                # optimizer state initialization would otherwise dominate.
                profiler = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                )
                profiler.start()
                profile_wall_start = monotonic()
            batch = shuffled_graphs[start:start + args.batch_size]
            batch_graphs = [graph for _, graph in batch]
            node_ids, edge_index, edge_weights, masked = _move_batch(batch_graphs, device)
            graph_sizes = [graph.node_ids.numel() for graph in batch_graphs]
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None,
            ):
                features = model.encode(
                    inputs, edge_index, edge_weights, graph_sizes=graph_sizes,
                )
                decoded = _decode_qa(
                    model, features, masked, batch_graphs,
                )
                pointer_loss = _copy_pointer_loss(
                    model, features[masked], masked, batch_graphs, node_ids[masked],
                )
                memory_keep_loss = _memory_keep_loss(
                    model, features, masked, batch_graphs,
                )
            losses = F.cross_entropy(
                decoded.logits.float(), node_ids[masked], reduction="none",
            )
            target_weights = torch.tensor(
                [weight for _, graph in batch for weight in graph.target_weights],
                device=device,
            )
            loss = (losses * target_weights).sum() / target_weights.sum()
            if decoded.scores is not None:
                candidate_loss = _candidate_loss(
                    decoded.scores, decoded.labels, args.candidate_objective,
                )
                loss = (
                    loss
                    + args.candidate_loss_weight * candidate_loss
                    / decoded.labels.ge(0).sum().clamp_min(1)
                )
            loss = (
                loss
                + COPY_POINTER_LOSS_WEIGHT * pointer_loss.float()
                + MEMORY_KEEP_LOSS_WEIGHT * memory_keep_loss.float()
            )
            if not bool(torch.isfinite(loss)):
                skipped_nonfinite += 1
                LOGGER.warning(
                    "epoch=%d batch=%d skipping non-finite loss (%s)",
                    epoch, batch_step, loss.detach().item(),
                )
                nonfinite_breaker.record(False, epoch=epoch, batch=batch_step)
                continue
            nonfinite_breaker.record(True, epoch=epoch, batch=batch_step)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            offset = 0
            token_losses = losses.detach()
            detached_weights = target_weights.detach()
            for workload, graph in batch:
                count = len(graph.target_nodes)
                graph_weights = detached_weights[offset:offset + count]
                train_loss_sums[workload] += (
                    token_losses[offset:offset + count] * graph_weights
                ).sum()
                train_weight_sums[workload] += graph_weights.sum().item()
                train_target_counts[workload] += count
                offset += count
            if profiler is not None:
                profiled_steps += 1
                profiler.step()
                if profiled_steps >= args.profile_steps:
                    profiler.stop()
                    wall = (monotonic() - profile_wall_start) / profiled_steps
                    print(
                        f"profiled {profiled_steps} steps at {wall:.3f} s/step wall",
                        flush=True,
                    )
                    averages = profiler.key_averages()
                    try:
                        print(
                            averages.table(sort_by="self_cuda_time_total", row_limit=30),
                            flush=True,
                        )
                    except (KeyError, ValueError):
                        pass
                    print(
                        averages.table(sort_by="self_cpu_time_total", row_limit=30),
                        flush=True,
                    )
                    trace_path = args.output.with_suffix(".trace.json")
                    profiler.export_chrome_trace(str(trace_path))
                    print(f"chrome trace: {trace_path}", flush=True)
                    raise SystemExit(0)
            if monotonic() >= next_checkpoint_at:
                now = monotonic()
                graphs_done = start + len(batch)
                graphs_total = len(shuffled_graphs)
                epoch_elapsed = now - epoch_started
                remaining_seconds = epoch_elapsed * (graphs_total - graphs_done) / graphs_done
                train_totals = {
                    name: value.item() for name, value in train_loss_sums.items()
                }
                partial_loss = sum(train_totals.values()) / sum(train_weight_sums.values())
                interval_loss = _interval_loss(
                    train_totals, train_weight_sums, last_row_loss_sums, last_row_weight_sums,
                )
                last_row_loss_sums = train_totals
                last_row_weight_sums = dict(train_weight_sums)
                metric_row = (
                    epoch - 1 + graphs_done / (graphs_total + 1),
                    now - training_started, epoch_elapsed,
                    partial_loss, interval_loss, None, _perplexity(partial_loss), None, None,
                    adamw_learning_rate, muon_learning_rate,
                    len(parser_warnings),
                    sum(warning.get("kind") == "tree_sitter_fallback" for warning in parser_warnings),
                    sum(warning.get("kind") == "parse_timeout" for warning in parser_warnings),
                    *(value for name in WORKLOADS for value in (
                        train_totals[name] / train_weight_sums[name] if train_weight_sums[name] else None,
                        train_target_counts[name], None, None, None,
                    )),
                    *model_metrics,
                )
                metric_rows.append(metric_row)
                write_diagnostics(
                    diagnostics_path,
                    epoch=epoch,
                    step=step,
                    event="periodic_checkpoint",
                    device=device,
                    gpu_memory_samples=gpu_memory_samples,
                    parser_warnings=parser_warnings,
                    latest_validation=latest_validation,
                    best_diagnostics=best_diagnostics,
                    best_epoch=best_epoch,
                    best_validation_accuracy=best_validation_accuracy,
                    best_validation_loss=best_validation_loss,
                )
                save_snapshot(
                    args.output,
                    checkpoint_metadata,
                    model,
                    device,
                    epoch,
                    step,
                    {
                        "epoch_shuffle_rng": epoch_shuffle_rng,
                        "step": step,
                        "loss_sums": train_totals,
                        "weight_sums": train_weight_sums,
                        "target_counts": train_target_counts,
                        "elapsed_seconds": monotonic() - epoch_started,
                    },
                    corpus_digest=corpus_digest,
                    latest_validation=latest_validation,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    rng=rng,
                    best_epoch=best_epoch,
                    best_validation_accuracy=best_validation_accuracy,
                    best_validation_loss=best_validation_loss,
                    best_train_loss=best_train_loss,
                    best_diagnostics=best_diagnostics,
                    stale_epochs=stale_epochs,
                    gpu_memory_samples=gpu_memory_samples,
                    metric_rows=metric_rows,
                    training_started=training_started,
                )
                with metrics_path.open("a", encoding="utf-8", newline="") as metrics_file:
                    csv.writer(metrics_file).writerow(metric_row)
                LOGGER.info(
                    "epoch=%d training progress %d/%d graphs (%.1f%%), elapsed %s, "
                    "interval_loss=%s, ETA %s until validation",
                    epoch, graphs_done, graphs_total, 100 * graphs_done / graphs_total,
                    timedelta(seconds=int(epoch_elapsed)),
                    f"{interval_loss:.4f}" if interval_loss is not None else "n/a",
                    timedelta(seconds=math.ceil(remaining_seconds)),
                )
                next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

        if preference_tensors:
            preference_order = list(preference_tensors)
            rng.shuffle(preference_order)
            for group in preference_order:
                rewards = torch.tensor(
                    [reward for _graphs, reward in group],
                    dtype=torch.float32, device=device,
                )
                advantages = rewards - rewards.mean()
                std = rewards.std(unbiased=False)
                if std > 0:
                    advantages = advantages / std.clamp_min(1e-8)
                else:
                    continue
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None,
                ):
                    log_probabilities = torch.stack([
                        _answer_log_probability(model, graphs, mask_id, device)
                        for graphs, _reward in group
                    ])
                    preference_loss = -(advantages * log_probabilities.float()).mean()
                if not bool(torch.isfinite(preference_loss)):
                    LOGGER.warning(
                        "epoch=%d skipping non-finite preference loss", epoch,
                    )
                    continue
                scaler.scale(preference_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        train_totals = dict(zip(WORKLOADS, torch.stack(list(train_loss_sums.values())).tolist()))
        if not sum(train_weight_sums.values()):
            raise ValueError(
                f"epoch {epoch} had no finite training batches; training has diverged"
            )
        train_loss = sum(train_totals.values()) / sum(train_weight_sums.values())
        train_by_workload = {
            name: {
                "loss": train_totals[name] / train_weight_sums[name] if count else None,
                "targets": count,
            }
            for name, count in train_target_counts.items()
        }
        graphs_per_second = len(shuffled_graphs) / (monotonic() - epoch_started)
        active_validation_tensors = [
            item for item in validation_tensors if source_priority(item) >= minimum_priority
        ]
        if not active_validation_tensors:
            raise ValueError(
                f"curriculum priority {minimum_priority} has no active validation graphs"
            )
        evaluation = _evaluate(
            model,
            active_validation_tensors,
            mask_id,
            device,
            label_to_id[UNKNOWN_LABEL],
            args.candidate_objective,
            autocast_dtype,
        )
        validation_loss = evaluation.loss
        validation_accuracy = evaluation.accuracy
        diagnostics = evaluation.diagnostics
        latest_validation = {
            "epoch": epoch,
            "loss": validation_loss,
            "accuracy": validation_accuracy,
            "by_target_vocabulary": diagnostics["by_target_vocabulary"],
            "by_target_category": diagnostics["by_target_category"],
            "by_workload": diagnostics["by_workload"],
            "candidate_readout": diagnostics["candidate_readout"],
        }
        finished = monotonic()
        train_perplexity = _perplexity(train_loss)
        validation_perplexity = _perplexity(validation_loss)
        tree_sitter_fallbacks = sum(
            warning.get("kind") == "tree_sitter_fallback" for warning in parser_warnings
        )
        parse_timeout_warnings = sum(
            warning.get("kind") == "parse_timeout" for warning in parser_warnings
        )
        interval_loss = _interval_loss(
            train_totals, train_weight_sums, last_row_loss_sums, last_row_weight_sums,
        )
        metric_row = (
                epoch, finished - training_started, finished - epoch_started,
                train_loss, interval_loss, validation_loss, train_perplexity, validation_perplexity,
                validation_accuracy, adamw_learning_rate, muon_learning_rate,
                len(parser_warnings), tree_sitter_fallbacks, parse_timeout_warnings,
                *(value for name in WORKLOADS for value in (
                    train_by_workload[name]["loss"], train_by_workload[name]["targets"],
                    diagnostics["by_workload"][name]["loss"],
                    diagnostics["by_workload"][name]["targets"],
                    diagnostics["by_workload"][name]["accuracy"],
                )),
                *model_metrics,
        )
        metric_rows.append(metric_row)
        with metrics_path.open("a", encoding="utf-8", newline="") as metrics_file:
            csv.writer(metrics_file).writerow(metric_row)
        scheduler.step(validation_loss if math.isfinite(validation_loss) else float("inf"))
        validation_improved = _checkpoint_improved(
            best_epoch,
            best_validation_accuracy,
            best_validation_loss,
            validation_accuracy,
            validation_loss,
            args.min_improvement,
        )
        training_improved = _training_improved(
            best_train_loss, train_loss, args.min_improvement,
        )
        if training_improved:
            best_train_loss = train_loss
        if validation_improved:
            best_validation_accuracy = validation_accuracy
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_diagnostics = diagnostics
            torch.save(
                checkpoint_payload(
                    checkpoint_metadata, model, epoch, step,
                    validation_loss, validation_accuracy,
                ),
                args.output,
            )
        stale_epochs = _next_stale_epochs(
            stale_epochs, training_improved, validation_improved,
        )
        write_diagnostics(
            diagnostics_path,
            epoch=epoch,
            step=step,
            event="epoch_end",
            device=device,
            gpu_memory_samples=gpu_memory_samples,
            parser_warnings=parser_warnings,
            latest_validation=latest_validation,
            best_diagnostics=best_diagnostics,
            best_epoch=best_epoch,
            best_validation_accuracy=best_validation_accuracy,
            best_validation_loss=best_validation_loss,
        )
        save_snapshot(
            args.output,
            checkpoint_metadata,
            model,
            device,
            epoch,
            step,
            None,
            corpus_digest=corpus_digest,
            latest_validation=latest_validation,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            rng=rng,
            best_epoch=best_epoch,
            best_validation_accuracy=best_validation_accuracy,
            best_validation_loss=best_validation_loss,
            best_train_loss=best_train_loss,
            best_diagnostics=best_diagnostics,
            stale_epochs=stale_epochs,
            gpu_memory_samples=gpu_memory_samples,
            metric_rows=metric_rows,
            training_started=training_started,
        )
        next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

        LOGGER.info(
            "epoch=%d batch_size=%d graphs_per_second=%.1f "
            "train_loss=%.4f validation_loss=%.4f "
            "train_perplexity=%.3f validation_perplexity=%.3f "
            "validation_accuracy=%.3f adamw_learning_rate=%.2e muon_learning_rate=%s "
            "skipped_nonfinite=%d",
            epoch, args.batch_size, graphs_per_second,
            train_loss, validation_loss,
            train_perplexity, validation_perplexity,
            validation_accuracy, adamw_learning_rate,
            f"{muon_learning_rate:.2e}" if muon_learning_rate is not None else "n/a",
            skipped_nonfinite,
        )
        if (
            args.patience is not None
            and stale_epochs >= args.patience
            and _can_early_stop(curriculum_stage, priority_levels)
        ):
            plateau_path = args.output.with_suffix(".plateau.json")
            ranked_rules = sorted(
                (item for item in diagnostics["by_parent_rule"].items() if item[0] != "<ROOT>"),
                key=lambda item: (-item[1]["mean_loss"], item[0]),
            )
            plateau_path.write_text(
                json.dumps({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "best_epoch": best_epoch,
                    "best_train_loss": best_train_loss,
                    "best_validation_accuracy": best_validation_accuracy,
                    "best_validation_loss": best_validation_loss,
                    "checks_without_improvement": stale_epochs,
                    "min_improvement": args.min_improvement,
                    "highest_loss_rules": [
                        {"rule": rule, **stats} for rule, stats in ranked_rules
                    ],
                    "highest_loss_nodes": diagnostics["highest_loss_nodes"],
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            LOGGER.info(
                "early stopping after %d epochs without training or validation improvement",
                stale_epochs,
            )
            LOGGER.info("plateau report: %s", plateau_path)
            break

    if best_diagnostics is None:
        raise RuntimeError("training ended without a best validation checkpoint")
    LOGGER.info("best checkpoint: %s (epoch %d)", args.output, best_epoch)
    LOGGER.info("validation diagnostics: %s", diagnostics_path)


if __name__ == "__main__":
    main()
