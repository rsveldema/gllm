from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from typing import Any, TextIO

import torch
from lark import Token, Tree
from torch import Tensor
from torch.nn import functional as F

from gllm import GrammarParser, ParseError, RelationalGraphPredictor


MASK_LABEL = "<MASK>"
UNKNOWN_LABEL = "<UNK>"
UNKNOWN_RELATION = "<UNK_RELATION>"
STRUCTURAL_RELATIONS = (
    "parent_to_child",
    "child_to_parent",
    "next_sibling",
)


@dataclass(frozen=True)
class ParsedGraph:
    source: str
    labels: tuple[str, ...]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]
    edges: tuple[tuple[str, int, int, float], ...]
    token_positions: tuple[int | None, ...]


@dataclass(frozen=True)
class TensorGraph:
    source: str
    node_ids: Tensor
    labels: tuple[str, ...]
    edge_index_by_relation: dict[int, Tensor]
    edge_weight_by_relation: dict[int, Tensor]
    parent_rules: tuple[str, ...]
    incident_relations: tuple[tuple[str, ...], ...]


def _node_label(node: Tree | Token) -> str:
    if isinstance(node, Token):
        return f"token:{node}"
    return f"rule:{node.data}"


def _parse_graph(source_name: str, text: str, parser: GrammarParser) -> ParsedGraph:
    try:
        tree = parser.parse(text).to_annotated_tree(resolve_ambiguity=True)
    except ParseError as exc:
        raise ValueError(f"cannot parse {source_name}: {exc}") from exc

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


def _input_documents(
    inputs: list[Path],
    skip_unreadable: bool = False,
    omitted_log: TextIO | None = None,
) -> list[tuple[str, str]]:
    files: set[Path] = set()
    for input_path in inputs:
        if input_path.is_file():
            files.add(input_path.resolve())
        elif input_path.is_dir():
            for path in input_path.rglob("*"):
                if path.is_file() and not any(
                    part.startswith(".") for part in path.relative_to(input_path).parts
                ):
                    files.add(path.resolve())
        else:
            raise FileNotFoundError(f"data path does not exist: {input_path}")

    if not files:
        raise ValueError("the data paths contain no files")

    documents: list[tuple[str, str]] = []
    for path in sorted(files):
        try:
            text = path.read_text(encoding="utf-8")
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
            documents.extend(
                (f"{path}:{line_number}", line.strip())
                for line_number, line in enumerate(text.splitlines(), 1)
                if line.strip()
            )
        else:
            documents.append((str(path), text.strip()))

    if len(documents) < 2:
        raise ValueError(
            "at least two non-empty documents are required for a train/validation split"
        )
    return documents


@lru_cache(maxsize=1)
def _parser_for_grammars(grammars: tuple[Path, ...]) -> GrammarParser:
    return GrammarParser.from_file(grammars)


def _parse_document(
    document: tuple[str, str], *, grammars: tuple[Path, ...],
) -> ParsedGraph | ValueError:
    parser = _parser_for_grammars(grammars)
    try:
        return _parse_graph(*document, parser)
    except ValueError as exc:
        return exc


def _parse_results(
    documents: list[tuple[str, str]], grammars: tuple[Path, ...], workers: int,
) -> Iterator[ParsedGraph | ValueError]:
    parse = partial(_parse_document, grammars=grammars)
    if workers == 1:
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
    graphs: list[ParsedGraph],
    validation_fraction: float,
    seed: int,
) -> tuple[list[ParsedGraph], list[ParsedGraph]]:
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
            masked = _select_masked_nodes(node_ids.numel(), mask_ratio, rng).to(device)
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


def _device(value: str) -> str:
    if value not in {"auto", "cpu", "cuda"}:
        raise argparse.ArgumentTypeError("must be auto, cpu, or cuda")
    return value


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a masked-node relational graph predictor for one grammar."
    )
    parser.add_argument("--grammar", type=Path, nargs="+", required=True, help="BNF grammar files")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        required=True,
        help="UTF-8 source files or directories; .txt files use one sample per non-empty line",
    )
    parser.add_argument("--output", type=Path, default=Path("checkpoints/model.pt"))
    parser.add_argument("--epochs", type=_positive_int, default=40)
    parser.add_argument("--hidden-dim", type=_positive_int, default=128)
    parser.add_argument("--layers", type=_positive_int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--mask-ratio", type=_probability, default=0.15)
    parser.add_argument("--validation-fraction", type=_probability, default=0.2)
    parser.add_argument("--patience", type=_positive_int, default=3)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=_device, default="auto")
    parser.add_argument(
        "--parse-workers", type=_positive_int, default=1,
        help="number of CPU processes that parse documents",
    )
    parser.add_argument(
        "--skip-unparseable",
        action="store_true",
        help="skip and report documents that do not match the selected grammar",
    )
    parser.add_argument(
        "--omitted-log",
        type=Path,
        help="append skipped file and sample details to this log",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="parse and count usable documents without training",
    )
    return parser.parse_args()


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
    log_context = (
        args.omitted_log.open("a", encoding="utf-8")
        if args.omitted_log is not None else nullcontext()
    )
    with log_context as omitted_log:
        print("Reading training inputs...", file=sys.stderr, flush=True)
        documents = _input_documents(args.data, args.skip_unparseable, omitted_log)
        total_documents = len(documents)
        workers = min(args.parse_workers, total_documents)
        print(
            f"Loaded {total_documents:,} samples. Parsing with {workers} CPU "
            f"process(es) and {len(args.grammar)} grammar files...",
            file=sys.stderr,
            flush=True,
        )
        parsed_graphs: list[ParsedGraph] = []
        skipped_count = 0
        skipped_examples: list[str] = []
        parse_started = monotonic()
        next_update = parse_started
        previous_file = None
        with closing(_parse_results(documents, tuple(args.grammar), workers)) as results:
            for index, (source, _) in enumerate(documents, 1):
                path, _, suffix = source.rpartition(":")
                file_path = path if suffix.isdecimal() and path.lower().endswith(".txt") else source
                now = monotonic()
                if file_path != previous_file or now >= next_update:
                    print(
                        f"Parsing {index:,}/{total_documents:,}: {source} "
                        f"({len(parsed_graphs):,} accepted, {skipped_count:,} skipped, "
                        f"{now - parse_started:.0f}s elapsed)",
                        file=sys.stderr,
                        flush=True,
                    )
                    previous_file = file_path
                    next_update = now + 5
                result = next(results)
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
        print(
            f"Finished parsing {total_documents:,} samples in {monotonic() - parse_started:.1f}s "
            f"({len(parsed_graphs):,} accepted, {skipped_count:,} skipped).",
            file=sys.stderr,
            flush=True,
        )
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

    labels = sorted({label for graph in train_graphs for label in graph.labels})
    label_to_id = {label: index for index, label in enumerate([UNKNOWN_LABEL, MASK_LABEL, *labels])}
    relation_names = {
        name
        for graph in parsed_graphs
        for name, _, _, _ in graph.edges
    }
    relation_names.update(STRUCTURAL_RELATIONS)
    relation_to_id = {
        name: index
        for index, name in enumerate([UNKNOWN_RELATION, *sorted(relation_names)])
    }
    train_tensors = _tensorize_graphs(train_graphs, label_to_id, relation_to_id)
    validation_tensors = _tensorize_graphs(validation_graphs, label_to_id, relation_to_id)

    model = RelationalGraphPredictor(
        vocab_size=len(label_to_id),
        hidden_dim=args.hidden_dim,
        num_relations=len(relation_to_id),
        num_layers=args.layers,
        dropout=args.dropout,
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
    best_epoch = 0
    stale_epochs = 0
    best_diagnostics: dict[str, Any] | None = None

    print(
        f"training {len(train_tensors)} documents, validating {len(validation_tensors)} "
        f"on {device}; vocab={len(label_to_id)}, relations={len(relation_to_id)}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_target_count = 0
        shuffled_graphs = train_tensors.copy()
        rng.shuffle(shuffled_graphs)
        for graph in shuffled_graphs:
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = _select_masked_nodes(node_ids.numel(), args.mask_ratio, rng).to(device)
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

        train_loss = train_loss_sum / train_target_count
        validation_loss, validation_accuracy, diagnostics = _evaluate(
            model,
            validation_tensors,
            mask_id,
            device,
            args.mask_ratio,
            args.seed + 1,
        )
        scheduler.step(validation_loss)
        improved = (
            best_epoch == 0
            or validation_loss < best_validation_loss * (1.0 - args.min_improvement)
        )
        if improved:
            best_validation_loss = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            best_diagnostics = diagnostics
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": {
                        name: value.detach().cpu()
                        for name, value in model.state_dict().items()
                    },
                    "vocabulary": label_to_id,
                    "relations": relation_to_id,
                    "grammar": (
                        str(args.grammar[0]) if len(args.grammar) == 1
                        else [str(path) for path in args.grammar]
                    ),
                    "config": {
                        "hidden_dim": args.hidden_dim,
                        "layers": args.layers,
                        "dropout": args.dropout,
                        "learning_rate": args.learning_rate,
                        "mask_ratio": args.mask_ratio,
                        "validation_fraction": args.validation_fraction,
                        "patience": args.patience,
                        "min_improvement": args.min_improvement,
                        "seed": args.seed,
                    },
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                },
                args.output,
            )
        else:
            stale_epochs += 1

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.3f} "
            f"learning_rate={optimizer.param_groups[0]['lr']:.2e}"
        )
        if stale_epochs >= args.patience:
            print(f"early stopping after {stale_epochs} validation checks without improvement")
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
