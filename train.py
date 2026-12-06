from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import zlib
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache, partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Any, TextIO, TypeVar

import torch
from lark import Token, Tree
from torch import Tensor
from torch.nn import functional as F

from gllm import GrammarParser, ParseError, RelationalGraphPredictor
from gllm.parser import RelationEdge
from gllm.tool_call import parse_tool_call
from gllm.qa import (
    ANSWER_CANDIDATE,
    LOGIC_SUPPORTED,
    OPENMP_ELIGIBLE,
    PHYSICS_SUPPORTED,
    question_tree,
)


MASK_LABEL = "<MASK>"
UNKNOWN_LABEL = "<UNK>"
UNKNOWN_RELATION = "<UNK_RELATION>"
STRUCTURAL_RELATIONS = (
    "parent_to_child",
    "child_to_parent",
    "next_sibling",
)
METRIC_COLUMNS = (
    "epoch", "elapsed_seconds", "epoch_seconds", "train_loss", "validation_loss",
    "train_perplexity", "validation_perplexity", "validation_accuracy", "learning_rate",
)
QA_METRIC_COLUMNS = ("qa_train_loss", "qa_validation_loss", "qa_validation_accuracy")
Sample = TypeVar("Sample")
PERIODIC_CHECKPOINT_NAME = re.compile(r"checkpoint-[0-9]{8}T[0-9]{12}Z\.pt")


def _save_periodic_checkpoint(directory: Path, payload: dict[str, Any]) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = directory / f"checkpoint-{timestamp}.pt"
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    snapshots = sorted(
        path for path in directory.iterdir()
        if path.is_file() and PERIODIC_CHECKPOINT_NAME.fullmatch(path.name)
    )
    for path in snapshots[:-3]:
        path.unlink(missing_ok=True)
    return destination


def _perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


@dataclass(frozen=True)
class ParsedGraph:
    source: str
    labels: tuple[str, ...]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    edges: tuple[tuple[str, int, int, float], ...]
    token_positions: tuple[int | None, ...]
    target_nodes: tuple[int, ...] = ()


@dataclass(frozen=True)
class QuestionSample:
    graph: ParsedGraph
    target: int


def _answer_candidates(graph: ParsedGraph) -> list[int]:
    return [target for name, _, target, _ in graph.edges if name == ANSWER_CANDIDATE]


def _openmp_candidates(graph: ParsedGraph) -> set[int]:
    return {target for name, _, target, _ in graph.edges if name == OPENMP_ELIGIBLE}


def _logic_candidates(graph: ParsedGraph) -> set[int]:
    return {target for name, _, target, _ in graph.edges if name == LOGIC_SUPPORTED}


def _physics_candidates(graph: ParsedGraph) -> set[int]:
    return {target for name, _, target, _ in graph.edges if name == PHYSICS_SUPPORTED}


def _question_groups(
    paths: list[Path], grammars: tuple[Path, ...], question_parser: GrammarParser,
) -> list[list[QuestionSample]]:
    groups: dict[tuple[str, str], list[QuestionSample]] = {}
    contexts: dict[tuple[str, str], Tree] = {}
    parsers: dict[str, GrammarParser] = {}
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            source = f"{path}:{line_number}"
            try:
                record = json.loads(line)
                domain = record.get("domain", "code")
                if domain in ("math", "tool"):
                    continue
                context = record["context"].strip()
                questions = record["questions"]
                if not context or not isinstance(questions, list) or not questions:
                    raise ValueError("expected a context and a nonempty questions list")
                if domain not in ("code", "logic", "physics"):
                    raise ValueError("QA domain must be code, logic, physics, math, or tool")
                key = (domain, context)
                if domain not in parsers:
                    start = {
                        "code": "translation_unit",
                        "logic": "logic_qa_context",
                        "physics": "physics_sample",
                    }[domain]
                    parsers[domain] = GrammarParser.from_file(grammars, start_symbol=start)
                if key not in contexts:
                    contexts[key] = parsers[domain].parse(context).to_annotated_tree(
                        resolve_ambiguity=True
                    )
                for item in questions:
                    question, answer = item["question"], item["answer"]
                    if not isinstance(question, str):
                        raise ValueError("question must be a string")
                    tree = question_tree(question, contexts[key], question_parser)
                    graph = _graph_from_tree(source, tree)
                    candidates = _answer_candidates(graph)
                    if eligible := _openmp_candidates(graph):
                        if type(answer) is not int or not 1 <= answer <= len(candidates):
                            raise ValueError("the OpenMP answer must be a one-based loop number")
                        target = answer - 1
                        if candidates[target] not in eligible:
                            raise ValueError("the labeled loop is outside the supported OpenMP pattern")
                    else:
                        targets = [
                            index for index, node in enumerate(candidates)
                            if graph.labels[node] == f"token:{answer}"
                        ]
                        if not isinstance(answer, str) or len(targets) != 1:
                            raise ValueError("expected a unique answer name")
                        (target,) = targets
                        if domain == "logic" and candidates[target] not in _logic_candidates(graph):
                            raise ValueError("the labeled answer does not follow from the premises")
                        if domain == "physics" and candidates[target] not in _physics_candidates(graph):
                            raise ValueError("the labeled answer does not match the physics context")
                    if len(candidates) < 2:
                        raise ValueError("training requires at least two candidates")
                    groups.setdefault(key, []).append(QuestionSample(graph, target))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
    if 0 < len(groups) < 2:
        raise ValueError("QA needs at least two distinct contexts for training and validation")
    return list(groups.values())


def _math_training_graphs(
    paths: list[Path], grammars: tuple[Path, ...],
) -> list[ParsedGraph]:
    parser: GrammarParser | None = None
    graphs: list[ParsedGraph] = []
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            source = f"{path}:{line_number}"
            try:
                record = json.loads(line)
                if record.get("domain") != "math":
                    continue
                if parser is None:
                    parser = _parser_for_grammars(grammars)
                question, answer = record["question"], record["answer"]
                if not isinstance(question, str) or not isinstance(answer, str):
                    raise ValueError("math question and answer must be strings")
                question, answer = question.strip(), answer.strip()
                if not question or not answer:
                    raise ValueError("math question and answer must be nonempty")
                sample = f"{question} Answer: {answer}."
                graph = _parse_graph(source, sample, parser)
                answer_start = len(question) + len(" Answer: ")
                answer_end = answer_start + len(answer)
                target_nodes = tuple(
                    index for index, position in enumerate(graph.token_positions)
                    if position is not None and answer_start <= position < answer_end
                )
                if not target_nodes:
                    raise ValueError("answer has no trainable tokens")
                graphs.append(replace(graph, target_nodes=target_nodes))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
    return graphs


def _tool_training_graphs(
    paths: list[Path], grammars: tuple[Path, ...],
) -> list[ParsedGraph]:
    parser: GrammarParser | None = None
    tool_parser: GrammarParser | None = None
    graphs: list[ParsedGraph] = []
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            source = f"{path}:{line_number}"
            try:
                record = json.loads(line)
                if record.get("domain") != "tool":
                    continue
                question, answer = record["question"], record["answer"]
                if (
                    not isinstance(question, str)
                    or not isinstance(answer, str)
                    or not question.strip()
                    or not answer.strip()
                ):
                    raise ValueError("tool question and answer must be nonempty strings")
                grammar = next(
                    (grammar for grammar in grammars if grammar.name == "tool_call.bnf"),
                    None,
                )
                if grammar is None:
                    raise ValueError("tool routing requires tool_call.bnf")
                if parser is None or tool_parser is None:
                    parser = GrammarParser.from_file(
                        grammars,
                        start_symbol="tool_training_sample",
                    )
                    tool_parser = GrammarParser.from_file([grammar])
                parse_tool_call(answer, tool_parser)
                sample = f"{question} <answer> {answer}"
                graph = _parse_graph(source, sample, parser)
                answer_start = len(question) + len(" <answer> ")
                answer_end = answer_start + len(answer)
                target_nodes = tuple(
                    index for index, position in enumerate(graph.token_positions)
                    if position is not None and answer_start <= position < answer_end
                )
                if not target_nodes:
                    raise ValueError("tool answer has no trainable tokens")
                graphs.append(replace(graph, target_nodes=target_nodes))
            except (AttributeError, KeyError, TypeError, ValueError, ParseError) as exc:
                raise ValueError(f"{source}: {exc}") from exc
    return graphs


@dataclass(frozen=True)
class InputFile:
    path: Path
    content_hash: str
    documents: list[tuple[str, str]]


@dataclass(frozen=True)
class TensorGraph:
    source: str
    node_ids: Tensor
    labels: tuple[str, ...]
    edge_index_by_relation: dict[int, Tensor]
    edge_weight_by_relation: dict[int, Tensor]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    target_nodes: tuple[int, ...] = ()


def _node_label(node: Tree | Token) -> str:
    if isinstance(node, Token):
        return f"token:{node}"
    return f"rule:{node.data}"


def _parse_graph(
    source_name: str, text: str, parser: GrammarParser, *, recover_cpp: bool = False,
) -> ParsedGraph:
    try:
        if recover_cpp:
            language = "c" if Path(source_name).suffix.lower() == ".c" else "cpp"
            tree = parser.parse_cpp_excerpt(text, language=language)
        elif Path(source_name).suffix.lower() in {".py", ".rs"}:
            language = {".py": "python", ".rs": "rust"}[Path(source_name).suffix.lower()]
            tree = parser.parse_source_excerpt(text, language=language)
        else:
            tree = parser.parse(text).to_annotated_tree(resolve_ambiguity=True)
    except ParseError as exc:
        if Path(source_name).suffix.lower() != ".md" or "\n" not in text:
            raise ValueError(f"cannot parse {source_name}: {exc}") from exc
        tree = _parse_prose_document(source_name, text, parser)
    return _graph_from_tree(source_name, tree)


def _parse_prose_document(source_name: str, text: str, parser: GrammarParser) -> Tree:
    sentences = []
    offset = 0
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        if line.strip():
            try:
                sentence = parser.parse(line).to_annotated_tree(resolve_ambiguity=True)
            except ParseError as exc:
                raise ValueError(f"cannot parse {source_name}:{line_number}: {exc}") from exc
            for token in sentence.scan_values(lambda node: isinstance(node, Token)):
                if token.start_pos is not None:
                    token.start_pos += offset
                if token.end_pos is not None:
                    token.end_pos += offset
            sentences.append(sentence)
        offset += len(line)

    document = Tree("prose_document", sentences)
    document.meta.relations = tuple(
        RelationEdge("next_sentence", first, second)
        for first, second in zip(sentences, sentences[1:])
    )
    return document


def _graph_from_tree(source_name: str, tree: Tree) -> ParsedGraph:
    labels: list[str] = []
    token_positions: list[int | None] = []
    parent_rules: list[str] = []
    children_by_node: list[list[int]] = []
    node_indices: dict[int, int] = {}

    def visit(node: Tree | Token, parent_rule: str) -> int:
        node_index = len(labels)
        node_indices[id(node)] = node_index
        labels.append(_node_label(node))
        token_positions.append(node.start_pos if isinstance(node, Token) else None)
        parent_rules.append(parent_rule)
        children_by_node.append([])
        if isinstance(node, Tree):
            for child in node.children:
                child_index = visit(child, str(node.data))
                children_by_node[node_index].append(child_index)
        return node_index

    visit(tree, "<ROOT>")
    edges: list[tuple[str, int, int, float]] = []
    incident: list[set[str]] = [set() for _ in labels]

    def add_edge(name: str, source_index: int, target_index: int, weight: float) -> None:
        edges.append((name, source_index, target_index, weight))
        incident[source_index].add(name)
        incident[target_index].add(name)

    for parent_index, children in enumerate(children_by_node):
        for child_index in children:
            add_edge("parent_to_child", parent_index, child_index, 1.0)
            add_edge("child_to_parent", child_index, parent_index, 1.0)
        for left, right in zip(children, children[1:]):
            add_edge("next_sibling", left, right, 1.0)

    def add_annotated_edges(node: Tree | Token) -> None:
        if not isinstance(node, Tree):
            return
        for relation in getattr(node.meta, "relations", ()):
            try:
                source_index = node_indices[id(relation.source)]
                target_index = node_indices[id(relation.target)]
            except KeyError as exc:
                raise ValueError(
                    f"relation {relation.name!r} in {source_name} references a node outside its parse tree"
                ) from exc
            add_edge(
                relation.name,
                source_index,
                target_index,
                relation.probability,
            )
        for child in node.children:
            add_annotated_edges(child)

    add_annotated_edges(tree)
    return ParsedGraph(
        source_name,
        tuple(labels),
        tuple(parent_rules),
        tuple(tuple(sorted(names)) for names in incident),
        tuple(edges),
        tuple(token_positions),
    )


def _input_files(
    inputs: list[Path],
    skip_unreadable: bool = False,
    omitted_log: TextIO | None = None,
    *,
    excluded_dirs: tuple[Path, ...] = (),
    extensions: frozenset[str] = frozenset(),
) -> list[InputFile]:
    files: set[Path] = set()
    skipped_dirs: set[Path] = set()

    def excluded(path: Path) -> bool:
        resolved = path.resolve()
        for directory in excluded_dirs:
            if resolved.is_relative_to(directory):
                skipped_dirs.add(directory)
                return True
        return False

    for input_path in inputs:
        if input_path.is_file():
            if not excluded(input_path):
                files.add(input_path.resolve())
        elif input_path.is_dir():
            if excluded(input_path):
                continue
            for root, dirs, names in os.walk(input_path):
                directory = Path(root)
                dirs[:] = [name for name in dirs if not name.startswith(".") and not excluded(directory / name)]
                for name in names:
                    path = directory / name
                    if not name.startswith(".") and path.is_file() and not excluded(path):
                        files.add(path.resolve())
        else:
            raise FileNotFoundError(f"data path does not exist: {input_path}")

    for path in sorted(skipped_dirs):
        print(f"Skipping excluded directory: {path}", file=sys.stderr)
        if omitted_log is not None:
            print(f"excluded directory: {path}", file=omitted_log)
    if extensions:
        unsupported = sorted(path for path in files if path.suffix not in extensions)
        for path in unsupported:
            print(f"Skipping unsupported extension: {path}", file=sys.stderr)
            if omitted_log is not None:
                print(f"unsupported extension: {path}", file=omitted_log)
        files.difference_update(unsupported)

    if not files:
        raise ValueError("the data paths contain no files")

    sources: list[InputFile] = []
    for path in sorted(files):
        try:
            content = path.read_bytes()
            text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as exc:
            if not skip_unreadable:
                raise ValueError(f"data file is not UTF-8: {path}") from exc
            message = f"skipping non-UTF-8 data file: {path}"
            print(message, file=sys.stderr)
            if omitted_log is not None:
                print(message, file=omitted_log)
            continue
        if not text.strip():
            if omitted_log is not None:
                print(f"empty data file: {path}", file=omitted_log)
            continue
        if path.suffix.lower() == ".txt":
            documents = [
                (f"{path}:{line_number}", line.strip())
                for line_number, line in enumerate(text.splitlines(), 1)
                if line.strip()
            ]
        else:
            documents = [(str(path), text.strip())]
        sources.append(InputFile(path, hashlib.sha256(content).hexdigest(), documents))

    if sum(len(source.documents) for source in sources) < 2:
        raise ValueError(
            "at least two non-empty documents are required for a train/validation split"
        )
    return sources


def _parse_cache_fingerprints(grammars: tuple[Path, ...]) -> tuple[str, str]:
    grammar_hashes = [hashlib.sha256(path.read_bytes()).digest() for path in grammars]
    sibling_hash = b""
    if len(grammars) == 1:
        # Standalone C/C++ parsing can also use its sibling English grammar.
        english = grammars[0].with_name("simple_english.bnf")
        if english != grammars[0] and english.is_file():
            sibling_hash = hashlib.sha256(english.read_bytes()).digest()
    grammar_checksum = hashlib.sha256(b"".join(grammar_hashes) + sibling_hash).hexdigest()

    # Retain the previous entry fingerprint so valid caches can be moved into
    # the checksum directory without reparsing.
    digest = hashlib.sha256(b"gllm-parse-cache-v1")
    digest.update(version("lark").encode())
    digest.update(version("tree-sitter").encode())
    digest.update(version("tree-sitter-python").encode())
    digest.update(version("tree-sitter-rust").encode())
    digest.update(b"".join(grammar_hashes))
    digest.update(hashlib.sha256(Path(inspect.getfile(GrammarParser)).read_bytes()).digest())
    recovery = Path(inspect.getfile(GrammarParser)).with_name("tree_sitter_recovery.py")
    digest.update(hashlib.sha256(recovery.read_bytes()).digest())
    digest.update(sibling_hash)
    for item in (ParsedGraph, _node_label, _parse_graph, _parse_prose_document, _graph_from_tree):
        digest.update(inspect.getsource(item).encode())
    return grammar_checksum, digest.hexdigest()


CACHE_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.json\.gz")


def _migrate_cache_entries(source: Path, destination: Path, fingerprint: str) -> None:
    key_prefix = b'{"key":"' + fingerprint.encode("ascii")
    for entry in source.glob("*.json.gz"):
        if not CACHE_ENTRY_NAME.fullmatch(entry.name) or not entry.is_file():
            continue
        try:
            with gzip.open(entry, "rb") as stream:
                matches = stream.read(len(key_prefix)) == key_prefix
        except (OSError, EOFError, zlib.error):
            matches = False
        target = destination / entry.name
        if matches and not target.exists():
            try:
                entry.replace(target)
            except FileNotFoundError:
                continue
        else:
            entry.unlink(missing_ok=True)


def _remove_cache_generation(directory: Path) -> None:
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        return
    print(f"Removed stale parse cache: {directory}", file=sys.stderr, flush=True)


def _prepare_parse_cache(
    root: Path, grammars: tuple[Path, ...], grammar_checksum: str, fingerprint: str,
) -> Path | None:
    grammar_paths = json.dumps([str(path.resolve()) for path in grammars])
    selection = hashlib.sha256(grammar_paths.encode()).hexdigest()
    current = root / grammar_checksum
    try:
        current.mkdir(parents=True, exist_ok=True)
        fingerprint_path = current / ".parse-fingerprint"
        try:
            previous_fingerprint = fingerprint_path.read_text(encoding="ascii")
        except FileNotFoundError:
            previous_fingerprint = None
        if previous_fingerprint != fingerprint:
            for entry in current.glob("*.json.gz"):
                if CACHE_ENTRY_NAME.fullmatch(entry.name):
                    entry.unlink(missing_ok=True)
            with NamedTemporaryFile(mode="w", dir=current, encoding="ascii", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(fingerprint)
            try:
                temporary.replace(fingerprint_path)
            finally:
                temporary.unlink(missing_ok=True)

        # Migrate caches written before content checksums became top-level
        # directories, where the path selection was an extra directory layer.
        legacy = root / selection
        legacy_generation = legacy / fingerprint
        if (
            legacy != current
            and not legacy.is_symlink()
            and not legacy_generation.is_symlink()
            and legacy_generation.is_dir()
        ):
            _migrate_cache_entries(legacy_generation, current, fingerprint)
        for generation in root.iterdir():
            if generation != current and not generation.is_symlink() and generation.is_dir():
                _remove_cache_generation(generation)
        _migrate_cache_entries(root, current, fingerprint)
    except OSError as exc:
        print(f"Could not prepare parse cache {root}: {exc}", file=sys.stderr)
        return None
    return current


def _load_parse_cache(
    path: Path, key: str, source: InputFile,
) -> list[ParsedGraph | ValueError] | None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data["key"] != key or len(data["results"]) != len(source.documents):
            return None
        results: list[ParsedGraph | ValueError] = []
        for (name, _), record in zip(source.documents, data["results"]):
            if isinstance(record, str):
                results.append(ValueError(record))
            else:
                results.append(ParsedGraph(
                    name,
                    tuple(record["labels"]),
                    tuple(record["parent_rules"]),
                    tuple(tuple(names) for names in record["incident_relations"]),
                    tuple(tuple(edge) for edge in record["edges"]),
                    tuple(record["token_positions"]),
                    tuple(record.get("target_nodes", ())),
                ))
        return results
    except (OSError, EOFError, ValueError, TypeError, KeyError, zlib.error):
        return None


def _store_parse_cache(
    path: Path, key: str, results: list[ParsedGraph | ValueError],
) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump({
                "key": key,
                "results": [
                    str(result) if isinstance(result, ValueError) else vars(result)
                    for result in results
                ],
            }, stream, separators=(",", ":"))
        temporary.replace(path)
    except OSError as exc:
        print(f"Could not write parse cache {path}: {exc}", file=sys.stderr)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _parser_for_grammars(grammars: tuple[Path, ...]) -> GrammarParser:
    return GrammarParser.from_file(grammars)


def _parse_document(
    document: tuple[str, str], *, grammars: tuple[Path, ...], cpp_excerpts: frozenset[str],
) -> ParsedGraph | ValueError:
    parser = _parser_for_grammars(grammars)
    try:
        return _parse_graph(*document, parser, recover_cpp=document[0] in cpp_excerpts)
    except ValueError as exc:
        return exc


def _parse_results(
    documents: list[tuple[str, str]], grammars: tuple[Path, ...], workers: int,
    cpp_excerpts: frozenset[str],
) -> Iterator[ParsedGraph | ValueError]:
    parse = partial(_parse_document, grammars=grammars, cpp_excerpts=cpp_excerpts)
    if workers <= 1:
        yield from map(parse, documents)
        return

    # Keep the queue bounded, preserving source order even when workers finish
    # at different times. Spawn keeps workers independent of CUDA state.
    with get_context("spawn").Pool(workers) as pool:
        batch_size = workers * 16
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            yield from pool.imap(parse, batch, chunksize=2)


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

        result.append(
            TensorGraph(
                graph.source,
                torch.tensor(
                    [label_to_id.get(label, label_to_id[UNKNOWN_LABEL]) for label in graph.labels],
                    dtype=torch.long,
                ),
                graph.labels,
                edge_index_by_relation,
                edge_weight_by_relation,
                graph.parent_rules,
                graph.incident_relations,
                graph.target_nodes,
            )
        )
    return result


def _select_masked_nodes(count: int, ratio: float, rng: random.Random) -> Tensor:
    mask_count = max(1, round(count * ratio))
    mask_count = min(mask_count, count)
    return torch.tensor(sorted(rng.sample(range(count), mask_count)), dtype=torch.long)


def _move_graph(
    graph: TensorGraph,
    device: torch.device,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor]]:
    return (
        graph.node_ids.to(device),
        {key: value.to(device) for key, value in graph.edge_index_by_relation.items()},
        {key: value.to(device) for key, value in graph.edge_weight_by_relation.items()},
    )


def _qa_epoch(
    model: RelationalGraphPredictor,
    samples: list[tuple[TensorGraph, Tensor, Tensor]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    loss_sum = 0.0
    correct = 0
    with torch.set_grad_enabled(optimizer is not None):
        for graph, candidates, target in samples:
            target = target.to(device)
            scores = model.answer_scores(*_move_graph(graph, device), candidates.to(device))
            loss = F.cross_entropy(scores, target)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            loss_sum += loss.item()
            correct += int(scores.argmax() == target)
    return loss_sum / len(samples), correct / len(samples)


def _evaluate(
    model: RelationalGraphPredictor,
    graphs: list[TensorGraph],
    mask_id: int,
    device: torch.device,
    mask_ratio: float,
    seed: int,
) -> tuple[float, float, dict[str, Any]]:
    model.eval()
    rng = random.Random(seed)
    loss_sum = 0.0
    correct = 0
    target_count = 0
    parent_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    relation_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    high_loss_nodes: list[dict[str, Any]] = []

    with torch.no_grad():
        for graph in graphs:
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = (
                torch.tensor(graph.target_nodes, dtype=torch.long)
                if graph.target_nodes
                else _select_masked_nodes(node_ids.numel(), mask_ratio, rng)
            ).to(device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            logits = model(inputs, edge_index, edge_weights)
            targets = node_ids[masked]
            losses = F.cross_entropy(logits[masked], targets, reduction="none")
            predictions = logits[masked].argmax(dim=-1)
            loss_sum += losses.sum().item()
            correct += (predictions == targets).sum().item()
            target_count += targets.numel()

            for node_index, loss in zip(masked.cpu().tolist(), losses.cpu().tolist()):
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
        "by_parent_rule": summarize(parent_totals),
        "by_relation": summarize(relation_totals),
        "highest_loss_nodes": high_loss_nodes[:20],
    }
    return loss_sum / target_count, correct / target_count, diagnostics


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _probability(value: str) -> float:
    result = float(value)
    if not 0.0 < result < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return result


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a masked-node relational graph predictor with configured grammars."
    )
    parser.add_argument("--grammar", type=Path, nargs="+", help="override the configured BNF grammar files")
    parser.add_argument("--config", type=Path, help="JSON file overriding the default training configuration")
    parser.add_argument("--epochs", type=_positive_int)
    parser.add_argument("--hidden-dim", type=_positive_int)
    parser.add_argument("--layers", type=_positive_int)
    parser.add_argument("--checkpoint-interval-seconds", type=_positive_int)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--mask-ratio", type=_probability, default=0.15)
    parser.add_argument("--validation-fraction", type=_probability, default=0.2)
    parser.add_argument("--patience", type=_positive_int, default=3)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--parse-workers", type=_positive_int,
        help="number of CPU processes that parse documents",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="parse and count usable documents without training",
    )
    args = parser.parse_args()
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
    skip_unparseable = config.get("skip_unparseable")
    if not isinstance(skip_unparseable, bool):
        parser.error(f"{config_path}: skip_unparseable must be a boolean")
    args.skip_unparseable = skip_unparseable
    for key in ("layers", "hidden_dim", "epochs", "checkpoint_interval_seconds", "parse_workers"):
        value = config.get(key)
        if type(value) is not int or value <= 0:
            parser.error(f"{config_path}: {key} must be a positive integer")
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.grammar is None:
        grammars = config.get("grammars")
        if not isinstance(grammars, list) or not grammars or any(
            not isinstance(path, str) or not path.strip() for path in grammars
        ):
            parser.error(f"{config_path}: grammars must be a non-empty list of file paths")
        args.grammar = [project_dir / path for path in grammars]
    excluded_dirs = config.get("excluded_dirs", [])
    if not isinstance(excluded_dirs, list) or any(
        not isinstance(path, str) or not path.strip() for path in excluded_dirs
    ):
        parser.error(f"{config_path}: excluded_dirs must be a list of directory paths")
    args.excluded_dirs = tuple((project_dir / path).resolve() for path in excluded_dirs)
    cpp_excerpts = config.get("cpp_excerpt_files", [])
    if not isinstance(cpp_excerpts, list) or any(
        not isinstance(path, str) or not path.strip() for path in cpp_excerpts
    ):
        parser.error(f"{config_path}: cpp_excerpt_files must be a list of C or C++ source paths")
    args.cpp_excerpt_files = frozenset(str((project_dir / path).resolve()) for path in cpp_excerpts)
    data = config.get("data")
    if not isinstance(data, list) or not data or any(
        not isinstance(path, str) or not path.strip() for path in data
    ):
        parser.error(f"{config_path}: data must be a non-empty list of file or directory paths")
    args.data = [project_dir / path for path in data]
    qa_data = config.get("qa_data", [])
    if not isinstance(qa_data, list) or any(
        not isinstance(path, str) or not path.strip() for path in qa_data
    ):
        parser.error(f"{config_path}: qa_data must be a list of JSONL file or directory paths")
    args.qa_data = []
    for path in qa_data:
        source = project_dir / path
        if source.is_dir():
            files = sorted(file for file in source.rglob("*.jsonl") if file.is_file())
            if not files:
                parser.error(f"{config_path}: no QA JSONL files found in {source}")
            args.qa_data.extend(files)
        else:
            args.qa_data.append(source)
    args.qa_data = list(dict.fromkeys(path.resolve() for path in args.qa_data))
    question_grammar = config.get("question_grammar", "grammars/code_question.bnf")
    if not isinstance(question_grammar, str) or not question_grammar.strip():
        parser.error(f"{config_path}: question_grammar must be a grammar file path")
    args.question_grammar = project_dir / question_grammar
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
    args.output = project_dir / output
    omitted_log = config.get("omitted_log")
    if omitted_log is not None and (not isinstance(omitted_log, str) or not omitted_log.strip()):
        parser.error(f"{config_path}: omitted_log must be a file path or null")
    args.omitted_log = project_dir / omitted_log if omitted_log is not None else None
    if args.omitted_log is not None and args.omitted_log.resolve() == args.output.resolve():
        parser.error(f"{config_path}: output and omitted_log must be different files")
    return args


def main() -> None:
    args = _arguments()
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if not 0.0 <= args.min_improvement < 1.0:
        raise ValueError("--min-improvement must be in [0, 1)")
    if args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be positive")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        device = torch.device("cuda")
    elif args.device == "auto" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.omitted_log is not None:
        args.omitted_log.parent.mkdir(parents=True, exist_ok=True)
        print(f"Writing omitted files and samples to {args.omitted_log}", file=sys.stderr, flush=True)
    log_context = (
        args.omitted_log.open("w", encoding="utf-8")
        if args.omitted_log is not None else nullcontext()
    )
    with log_context as omitted_log:
        print("Reading training inputs...", file=sys.stderr, flush=True)
        grammars = tuple(args.grammar)
        grammar_checksum, fingerprint = _parse_cache_fingerprints(grammars)
        cache_dir = _prepare_parse_cache(
            args.output.parent / "parse-cache", grammars, grammar_checksum, fingerprint,
        )
        if cache_dir is not None:
            print(f"Using parse cache: {cache_dir}", file=sys.stderr, flush=True)
        sources = _input_files(
            args.data, args.skip_unparseable, omitted_log,
            excluded_dirs=args.excluded_dirs, extensions=args.data_extensions,
        )
        total_documents = sum(len(source.documents) for source in sources)
        cpp_excerpts = args.cpp_excerpt_files.intersection(str(source.path) for source in sources)
        recovery_key = ""
        if cpp_excerpts:
            recovery_source = Path(inspect.getfile(GrammarParser)).with_name("cpp_recovery.py")
            recovery_digest = hashlib.sha256(recovery_source.read_bytes())
            for package in ("tree-sitter", "tree-sitter-c", "tree-sitter-cpp"):
                recovery_digest.update(version(package).encode())
            recovery_key = recovery_digest.hexdigest()
        cache_entries = {}
        documents = []
        reused_count = 0
        for source in sources:
            file_id = hashlib.sha256(str(source.path).encode("utf-8", "surrogatepass")).hexdigest()
            cache_path = cache_dir / f"{file_id}.json.gz" if cache_dir is not None else None
            key = fingerprint + source.content_hash
            if str(source.path) in cpp_excerpts:
                key += recovery_key
            cached = _load_parse_cache(cache_path, key, source) if cache_path is not None else None
            cache_entries[source.path] = (cache_path, key, cached)
            if cached is None:
                documents.extend(source.documents)
            else:
                reused_count += len(cached)

        workers = min(args.parse_workers, len(documents))
        print(
            f"Loaded {total_documents:,} samples ({reused_count:,} cached). "
            f"Parsing {len(documents):,} uncached samples with {workers} CPU "
            f"process(es) and {len(grammars)} grammar files...",
            file=sys.stderr,
            flush=True,
        )
        parsed_graphs: list[ParsedGraph] = []
        skipped_count = 0
        skipped_examples: list[str] = []
        parse_started = monotonic()
        next_update = parse_started
        index = 0
        with closing(_parse_results(documents, grammars, workers, cpp_excerpts)) as results:
            for source in sources:
                cache_path, key, cached = cache_entries[source.path]
                file_results: list[ParsedGraph | ValueError] = []
                for offset, (name, _) in enumerate(source.documents):
                    index += 1
                    now = monotonic()
                    if offset == 0 or now >= next_update:
                        action = "Using cached sample" if cached is not None else "Parsing"
                        print(
                            f"{action} {index:,}/{total_documents:,}: {name} "
                            f"({len(parsed_graphs):,} accepted, {skipped_count:,} skipped, "
                            f"{now - parse_started:.0f}s elapsed)",
                            file=sys.stderr,
                            flush=True,
                        )
                        next_update = now + 5
                    if cached is None:
                        result = next(results)
                        if cache_path is not None:
                            file_results.append(result)
                    else:
                        result = cached[offset]
                    if isinstance(result, ValueError):
                        if not args.skip_unparseable:
                            raise result
                        skipped_count += 1
                        if omitted_log is not None:
                            print(result, file=omitted_log)
                        if len(skipped_examples) < 10:
                            skipped_examples.append(str(result))
                    else:
                        parsed_graphs.append(result)
                if cached is None and cache_path is not None:
                    _store_parse_cache(cache_path, key, file_results)
        print(
            f"Finished parsing {total_documents:,} samples in {monotonic() - parse_started:.1f}s "
            f"({len(parsed_graphs):,} accepted, {skipped_count:,} skipped).",
            file=sys.stderr,
            flush=True,
        )
    math_graphs = _math_training_graphs(args.qa_data, grammars)
    parsed_graphs.extend(math_graphs)
    if math_graphs:
        print(f"Added {len(math_graphs)} math question-answer training samples.")
    tool_graphs = _tool_training_graphs(args.qa_data, grammars)
    parsed_graphs.extend(tool_graphs)
    if tool_graphs:
        print(f"Added {len(tool_graphs)} tool-routing training samples.")
    if skipped_count:
        print(
            f"skipped {skipped_count} documents that did not match the grammar",
            file=sys.stderr,
        )
        for error in skipped_examples:
            print(f"  {error}", file=sys.stderr)
        if skipped_count > len(skipped_examples):
            print(
                f"  ... {skipped_count - len(skipped_examples)} additional documents omitted",
                file=sys.stderr,
            )
    train_questions = []
    validation_questions = []
    if args.qa_data:
        print("Parsing QA questions and contexts...", file=sys.stderr, flush=True)
        groups = _question_groups(
            args.qa_data,
            grammars,
            GrammarParser.from_file([args.question_grammar]),
        )
        if groups:
            train_groups, validation_groups = _split_graphs(
                groups,
                args.validation_fraction,
                args.seed,
            )
            train_questions = [sample for group in train_groups for sample in group]
            validation_questions = [sample for group in validation_groups for sample in group]
        else:
            train_groups, validation_groups = [], []
        print(
            f"QA: {len(train_questions)} training questions across {len(train_groups)} contexts, "
            f"{len(validation_questions)} validation questions across {len(validation_groups)} contexts"
        )
    if args.check_data:
        print(len(parsed_graphs))
        return
    if len(parsed_graphs) < 2:
        raise ValueError(
            f"only {len(parsed_graphs)} documents matched the grammar; "
            "at least two are required for training and validation"
        )
    train_graphs, validation_graphs = _split_graphs(
        parsed_graphs,
        args.validation_fraction,
        args.seed,
    )

    qa_train_graphs = [sample.graph for sample in train_questions]
    qa_validation_graphs = [sample.graph for sample in validation_questions]
    labels = sorted({label for graph in train_graphs + qa_train_graphs for label in graph.labels})
    label_to_id = {label: index for index, label in enumerate([UNKNOWN_LABEL, MASK_LABEL, *labels])}
    relation_names = {
        name
        for graph in parsed_graphs + qa_train_graphs + qa_validation_graphs
        for name, _, _, _ in graph.edges
    }
    relation_names.update(STRUCTURAL_RELATIONS)
    relation_to_id = {
        name: index
        for index, name in enumerate([UNKNOWN_RELATION, *sorted(relation_names)])
    }
    train_tensors = _tensorize_graphs(train_graphs, label_to_id, relation_to_id)
    validation_tensors = _tensorize_graphs(validation_graphs, label_to_id, relation_to_id)

    def tensor_questions(samples: list[QuestionSample]) -> list[tuple[TensorGraph, Tensor, Tensor]]:
        tensors = _tensorize_graphs(
            [sample.graph for sample in samples], label_to_id, relation_to_id,
        )
        return [
            (tensor, torch.tensor(_answer_candidates(sample.graph)), torch.tensor(sample.target))
            for tensor, sample in zip(tensors, samples)
        ]

    qa_train_tensors = tensor_questions(train_questions)
    qa_validation_tensors = tensor_questions(validation_questions)
    model = RelationalGraphPredictor(
        vocab_size=len(label_to_id),
        hidden_dim=args.hidden_dim,
        num_relations=len(relation_to_id),
        num_layers=args.layers,
        dropout=args.dropout,
        qa_enabled=bool(train_questions),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )
    mask_id = label_to_id[MASK_LABEL]
    rng = random.Random(args.seed)
    best_validation_loss = float("inf")
    best_selection_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    best_diagnostics: dict[str, Any] | None = None

    print(
        f"training {len(train_tensors)} documents, validating {len(validation_tensors)} "
        f"on {device}; vocab={len(label_to_id)}, relations={len(relation_to_id)}"
    )
    metrics_path = args.output.with_suffix(".metrics.csv")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metric_columns = METRIC_COLUMNS + (QA_METRIC_COLUMNS if train_questions else ())
    with metrics_path.open("w", encoding="utf-8", newline="") as metrics_file:
        csv.writer(metrics_file).writerow(metric_columns)
    print(f"training metrics: {metrics_path}", flush=True)

    checkpoint_metadata = {
        "vocabulary": label_to_id,
        "relations": relation_to_id,
        "grammar": (
            str(args.grammar[0]) if len(args.grammar) == 1
            else [str(path) for path in args.grammar]
        ),
        "config": {
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "epochs": args.epochs,
            "checkpoint_interval_seconds": args.checkpoint_interval_seconds,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "mask_ratio": args.mask_ratio,
            "validation_fraction": args.validation_fraction,
            "patience": args.patience,
            "min_improvement": args.min_improvement,
            "seed": args.seed,
        },
    }
    if train_questions:
        checkpoint_metadata["question_grammar"] = str(args.question_grammar)

    def checkpoint_payload(epoch: int, step: int, validation_loss: float | None) -> dict[str, Any]:
        return {
            **checkpoint_metadata,
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "epoch": epoch,
            "step": step,
            "validation_loss": validation_loss,
        }

    training_started = monotonic()
    next_checkpoint_at = training_started + args.checkpoint_interval_seconds

    def save_if_due(epoch: int, step: int, validation_loss: float | None = None) -> None:
        nonlocal next_checkpoint_at
        if monotonic() >= next_checkpoint_at:
            path = _save_periodic_checkpoint(
                args.output.parent, checkpoint_payload(epoch, step, validation_loss)
            )
            print(f"periodic checkpoint: {path} (epoch {epoch}, step {step})", flush=True)
            next_checkpoint_at = monotonic() + args.checkpoint_interval_seconds

    for epoch in range(1, args.epochs + 1):
        epoch_started = monotonic()
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        train_loss_sum = 0.0
        train_target_count = 0
        shuffled_graphs = train_tensors.copy()
        rng.shuffle(shuffled_graphs)
        for step, graph in enumerate(shuffled_graphs, 1):
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = _select_masked_nodes(node_ids.numel(), args.mask_ratio, rng)
            if graph.target_nodes:
                masked = torch.unique(
                    torch.cat((masked, torch.tensor(graph.target_nodes, dtype=torch.long)))
                )
            masked = masked.to(device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            logits = model(inputs, edge_index, edge_weights)
            loss = F.cross_entropy(logits[masked], node_ids[masked])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count = masked.numel()
            train_loss_sum += loss.item() * count
            train_target_count += count
            save_if_due(epoch, step)

        qa_metrics = ()
        if qa_train_tensors:
            rng.shuffle(qa_train_tensors)
            qa_train_loss, _ = _qa_epoch(model, qa_train_tensors, device, optimizer)
        train_loss = train_loss_sum / train_target_count
        validation_loss, validation_accuracy, diagnostics = _evaluate(
            model,
            validation_tensors,
            mask_id,
            device,
            args.mask_ratio,
            args.seed + 1,
        )
        selection_loss = validation_loss
        if qa_validation_tensors:
            qa_validation_loss, qa_accuracy = _qa_epoch(model, qa_validation_tensors, device)
            qa_metrics = (qa_train_loss, qa_validation_loss, qa_accuracy)
            diagnostics["qa"] = dict(zip(QA_METRIC_COLUMNS, qa_metrics))
            selection_loss += qa_validation_loss
        finished = monotonic()
        save_if_due(epoch, step, validation_loss)
        train_perplexity = _perplexity(train_loss)
        validation_perplexity = _perplexity(validation_loss)
        with metrics_path.open("a", encoding="utf-8", newline="") as metrics_file:
            csv.writer(metrics_file).writerow((
                epoch, finished - training_started, finished - epoch_started,
                train_loss, validation_loss, train_perplexity, validation_perplexity,
                validation_accuracy, learning_rate, *qa_metrics,
            ))
        scheduler.step(selection_loss)
        improved = (
            best_epoch == 0
            or selection_loss < best_selection_loss * (1.0 - args.min_improvement)
        )
        if improved:
            best_validation_loss = validation_loss
            best_selection_loss = selection_loss
            best_epoch = epoch
            stale_epochs = 0
            best_diagnostics = diagnostics
            torch.save(checkpoint_payload(epoch, step, validation_loss), args.output)
        else:
            stale_epochs += 1

        qa_summary = "".join(
            f" {name}={value:.4f}" for name, value in zip(QA_METRIC_COLUMNS, qa_metrics)
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"train_perplexity={train_perplexity:.3f} "
            f"validation_perplexity={validation_perplexity:.3f} "
            f"validation_accuracy={validation_accuracy:.3f} "
            f"learning_rate={learning_rate:.2e}{qa_summary}",
            flush=True,
        )
        if stale_epochs >= args.patience:
            plateau_path = args.output.with_suffix(".plateau.json")
            ranked_rules = sorted(
                (item for item in diagnostics["by_parent_rule"].items() if item[0] != "<ROOT>"),
                key=lambda item: (-item[1]["mean_loss"], item[0]),
            )
            plateau_path.write_text(
                json.dumps({
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_validation_loss,
                    **({"qa": diagnostics["qa"], "selection_loss": selection_loss,
                        "best_selection_loss": best_selection_loss} if qa_metrics else {}),
                    "checks_without_improvement": stale_epochs,
                    "min_improvement": args.min_improvement,
                    "highest_loss_rules": [
                        {"rule": rule, **stats} for rule, stats in ranked_rules
                    ],
                    "highest_loss_nodes": diagnostics["highest_loss_nodes"],
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"early stopping after {stale_epochs} validation checks without improvement")
            print(f"plateau report: {plateau_path}")
            break

    if best_diagnostics is None:
        raise RuntimeError("training ended without a best validation checkpoint")
    diagnostics_path = args.output.with_name(f"{args.output.stem}.diagnostics.json")
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("w", encoding="utf-8") as diagnostics_file:
        json.dump(
            {
                "best_epoch": best_epoch,
                "validation_loss": best_validation_loss,
                **best_diagnostics,
            },
            diagnostics_file,
            indent=2,
        )
        diagnostics_file.write("\n")
    print(f"best checkpoint: {args.output} (epoch {best_epoch})")
    print(f"validation diagnostics: {diagnostics_path}")


if __name__ == "__main__":
    main()
