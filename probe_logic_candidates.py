"""Probe frozen logic graph states with a shared candidate readout."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from cli import NextWordPredictor
from generate_logic_two_hop import QUESTION, ROOT
from train import (
    MASK_LABEL,
    _move_batch,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
)


@torch.no_grad()
def extract(predictor, path, device, batch_size=16):
    rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    if not rows or len(rows) % 4:
        raise ValueError(f"{path}: expected complete groups of four")
    features, targets = [], []
    for start in range(0, len(rows), batch_size):
        graphs, candidate_indices = [], []
        offset = 0
        for number, row in enumerate(rows[start:start + batch_size], start + 1):
            query = QUESTION.match(row["question"])
            if query is None:
                raise ValueError(f"{path}:{number}: expected a two-candidate logic question")
            options = query.groups()[1:]
            graph = _text_answer_graph(
                f"{path}:{number}", _qa_jsonl_record(row["context"], row["question"], ""),
                complete_answer=False, tokenizer=predictor.tokenizer,
            )
            candidates = [source for name, source, _, _ in graph.edges if name == "logic_candidate"]
            if len(candidates) != len(options):
                raise ValueError(f"{path}:{number}: expected exactly two candidate nodes")
            candidate_indices.append([offset + candidate for candidate in candidates])
            targets.append(options.index(row["answer"]))
            graphs.append(graph)
            offset += len(graph.labels)
        tensors = _tensorize_graphs(graphs, predictor.vocabulary, predictor.relations)
        nodes, edges, weights, masked = _move_batch(tensors, device)
        nodes[masked] = predictor.vocabulary[MASK_LABEL]
        states = predictor.model.encode(nodes, edges, weights)
        features.append(states[torch.tensor(candidate_indices, device=device)].cpu())
    return torch.cat(features), torch.tensor(targets)


@torch.no_grad()
def score(readout, features, labels):
    correct = readout(features).squeeze(-1).argmax(dim=-1).eq(labels)
    return {
        "exact": int(correct.sum()),
        "total": correct.numel(),
        "order_1": int(correct[::2].sum()),
        "order_2": int(correct[1::2].sum()),
        "both_orders": int(correct.view(-1, 2).all(dim=1).sum()),
        "complete_groups": int(correct.view(-1, 4).all(dim=1).sum()),
        "groups": correct.numel() // 4,
    }


def train_readout(kind, train, validation, epochs):
    torch.manual_seed(42)
    width = train[0].shape[-1]
    readout = nn.Linear(width, 1)
    if kind == "mlp":
        readout = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(readout.parameters(), lr=1e-3)
    best_key = (-1, float("-inf"))
    best_state = None
    for epoch in range(1, epochs + 1):
        for indices in torch.randperm(len(train[1])).split(32):
            opt.zero_grad()
            scores = readout(train[0][indices]).squeeze(-1)
            F.cross_entropy(scores, train[1][indices]).backward()
            opt.step()
        with torch.no_grad():
            val_scores = readout(validation[0]).squeeze(-1)
            accuracy = int(val_scores.argmax(dim=-1).eq(validation[1]).sum())
            loss = F.cross_entropy(val_scores, validation[1]).item()
        key = (accuracy, -loss)
        if key > best_key:
            best_key = key
            best_state = {name: value.clone() for name, value in readout.state_dict().items()}
            best_epoch = epoch
    readout.load_state_dict(best_state)
    return readout, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/focused-logic-balanced.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = NextWordPredictor(args.checkpoint)
    predictor.model.to(device)
    predictor.model.requires_grad_(False)
    datasets = {
        "train": ROOT / "curriculum_qa/logic_balanced_train.jsonl",
        "validation": ROOT / "curriculum_qa/logic_balanced_validation.jsonl",
        "held_out": ROOT / "tests/score_logic_balanced.jsonl",
    }
    splits = {name: extract(predictor, path, device) for name, path in datasets.items()}
    for kind in ("linear", "mlp"):
        readout, epoch = train_readout(kind, splits["train"], splits["validation"], args.epochs)
        print(json.dumps({
            "readout": kind, "best_epoch": epoch,
            **{name: score(readout, *data) for name, data in splits.items()},
        }), flush=True)


if __name__ == "__main__":
    main()
