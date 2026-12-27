"""Teacher-forced prose-fit diagnostic for one checkpoint.

Tracks whether a checkpoint has fit its prose training data, which is the
leading indicator for free-running generation quality: free-running answers
only survive once per-token teacher-forced accuracy approaches ~0.95.

For every record three measurements are taken:
  A  training-style teacher-forced prediction (CompletionExample.graphs path)
  B  inference-style teacher-forced prediction (the cli generation loop
     replicated step by step with the gold prefix)
  C  free-running greedy generation (capped; answer-memory caching only
     activates at 128 generated tokens, above the default cap)

A and B must agree exactly; any difference flags train/inference graph skew.
Old checkpoints with narrower copy heads load too: the head width is inferred
from the state dict.

Usage:
    .venv/bin/python diagnose_prose_fit.py \
        --checkpoint checkpoints/all-in-one-candidate.pt.resume-XXX.pt \
        --records curriculum_qa/prose_reading_3.jsonl --count 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from gllm import RelationalGraphPredictor
from gllm.bpe import ByteBPE
from train import (
    ANSWER_END,
    ANSWER_MEMORY_RELATION,
    ANSWER_TOKEN_PREFIX,
    MASK_LABEL,
    ROTARY_RELATIONS,
    TEXT_COMPLETION_WINDOW,
    CompletionExample,
    _decode_qa,
    _move_graph,
    _qa_jsonl_record,
    _tensorize_graphs,
    _text_answer_graph,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_RECORDS = ROOT / "curriculum_qa" / "prose_reading_3.jsonl"


def infer_copy_width(state_dict: dict[str, torch.Tensor]) -> int:
    """Copy-head slot count, inferred so old narrow-head checkpoints load."""
    return int(state_dict["copy_start_head.weight"].shape[0])


def load_checkpoint(path: Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = ByteBPE(checkpoint["bpe_merges"])
    vocabulary = checkpoint["vocabulary"]
    relations = checkpoint["relations"]
    config = checkpoint["config"]
    state_dict = checkpoint["model_state_dict"]
    answer_memory_slots = config["answer_memory_slots"]
    model = RelationalGraphPredictor(
        vocab_size=len(vocabulary),
        hidden_dim=config["hidden_dim"],
        num_relations=len(relations),
        num_layers=config["layers"],
        dropout=config["dropout"],
        qa_enabled=bool(config["candidate_loss_weight"]),
        rotary_relation_ids=[
            relations[name]
            for name in (*ROTARY_RELATIONS, *(
                (ANSWER_MEMORY_RELATION,) if answer_memory_slots else ()
            ))
            if name in relations
        ],
        relation_bases=config["relation_bases"],
        ffn_multiplier=config["ffn_multiplier"],
        layer_loop=(
            tuple(config["layer_loop"]) if config.get("layer_loop") is not None else None
        ),
        layer_gates=bool(config.get("layer_gates")),
        max_copy_candidates=infer_copy_width(state_dict),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "vocabulary": vocabulary,
        "relations": relations,
        "config": config,
        "device": device,
    }


def load_records(path: Path, count: int) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record.get("question"), str) or not record["question"].strip():
            raise ValueError(f"{path}: question must be a nonempty string")
        if not isinstance(record.get("answer"), str) or not record["answer"]:
            raise ValueError(f"{path}: answer must be a nonempty string")
        records.append(record)
        if count and len(records) >= count:
            break
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def teacher_forced_training_style(state: dict, record: dict, gold_labels: list[str]) -> dict:
    """A: per-slot argmax accuracy and mean gold log-prob on training graphs."""
    model = state["model"]
    tokenizer = state["tokenizer"]
    device = state["device"]
    config = state["config"]
    example = CompletionExample(
        "diagnose", record["context"], record["question"], record["answer"],
        record.get("output_type", "prose"), -1,
    )
    parsed = example.graphs(
        tokenizer,
        answer_history_width=config["answer_history_width"],
        answer_memory_slots=config["answer_memory_slots"],
        pause_tokens=config["pause_tokens"],
    )
    tensors = _tensorize_graphs(parsed, state["vocabulary"], state["relations"])
    mask_id = state["vocabulary"][MASK_LABEL]
    correct = total = 0
    logprob = 0.0
    with torch.inference_mode():
        for graph in tensors:
            node_ids, edge_index, edge_weights = _move_graph(graph, device)
            masked = torch.tensor(graph.target_nodes, dtype=torch.long, device=device)
            inputs = node_ids.clone()
            inputs[masked] = mask_id
            features = model.encode(inputs, edge_index, edge_weights)
            decoded = _decode_qa(model, features, masked, [graph])
            logits = decoded.logits.float()
            targets = node_ids[masked]
            correct += int((logits.argmax(-1) == targets).sum())
            total += targets.numel()
            logprob += F.log_softmax(logits, -1).gather(1, targets[:, None]).sum().item()
    return {
        "accuracy": correct / max(total, 1),
        "logprob": logprob / max(total, 1),
        "targets": total,
    }


def inference_style_loop(
    state: dict, record: dict, gold_tokens: list[int], gold_labels: list[str],
    labels: list[str], label_ids: torch.Tensor, token_ids: list[int | None],
    teacher_forced: bool, max_tokens: int,
) -> dict:
    """B (teacher_forced=True) or C (False): the cli generation loop replicated.

    With teacher_forced=True the gold prefix is fed and each step's argmax is
    compared against the gold next token. With False the argmax token is
    appended, reproducing free-running greedy generation.
    """
    model = state["model"]
    tokenizer = state["tokenizer"]
    device = state["device"]
    config = state["config"]
    vocabulary = state["vocabulary"]
    mask_id = vocabulary[MASK_LABEL]
    context = record["context"]
    question = record["question"]
    output_type = record.get("output_type", "prose")

    history: list[int] = []
    generated: list[int] = []
    utf8_tail = b""
    match = steps = 0
    logprob = 0.0
    first_divergence: int | None = None
    with torch.inference_mode():
        for step in range(max_tokens + 1):
            tokens = history[-TEXT_COMPLETION_WINDOW:]
            record_json = _qa_jsonl_record(context, question, "", output_type=output_type)
            graph = _text_answer_graph(
                "<completion>", record_json, complete_answer=False, tokenizer=tokenizer,
                answer_tokens=tokens,
                answer_history_width=config["answer_history_width"],
                pause_tokens=config["pause_tokens"],
            )
            (inputs,) = _tensorize_graphs([graph], vocabulary, state["relations"])
            inputs.node_ids[list(graph.target_nodes)] = mask_id
            node_ids, edge_index, edge_weights = _move_graph(inputs, device)
            features = model.encode(node_ids, edge_index, edge_weights)
            decoded = _decode_qa(
                model, features,
                torch.tensor(graph.target_nodes[-1:], device=device),
                [inputs], last_only=True,
            )
            scores = decoded.logits[0, label_ids]
            tails = [
                (b"" if not utf8_tail else None) if token is None
                else tokenizer.utf8_tail(utf8_tail, token)
                for token in token_ids
            ]
            allowed = [tail is not None for tail in tails]
            scores = scores.masked_fill(
                ~torch.tensor(allowed, device=device), -torch.inf,
            )
            choice = int(scores.argmax())
            predicted = labels[choice]
            if teacher_forced:
                gold_index = labels.index(gold_labels[step])
                steps += 1
                if predicted == gold_labels[step]:
                    match += 1
                elif first_divergence is None:
                    first_divergence = step
                logprob += F.log_softmax(scores.float(), -1)[gold_index].item()
                if step >= len(gold_tokens):
                    break
                utf8_tail = tails[gold_index] or b""
                history.append(gold_tokens[step])
            else:
                if predicted == ANSWER_END:
                    break
                token = token_ids[choice]
                if token is None:
                    break
                utf8_tail = tails[choice] or b""
                generated.append(token)
                history.append(token)
    if teacher_forced:
        return {
            "accuracy": match / max(steps, 1),
            "logprob": logprob / max(steps, 1),
            "first_divergence": first_divergence,
            "steps": steps,
        }
    return {"completion": tokenizer.decode(generated), "generated_tokens": len(generated)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--count", type=int, default=0, help="limit records (0 = all)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--max-tokens", type=int, default=TEXT_COMPLETION_WINDOW,
                        help="cap for teacher-forced steps and free-running generation")
    parser.add_argument("--skip-generation", action="store_true",
                        help="skip the free-running (C) measurement")
    parser.add_argument("--output", type=Path, help="write full results as JSON")
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    state = load_checkpoint(args.checkpoint, device)
    tokenizer = state["tokenizer"]
    vocabulary = state["vocabulary"]
    labels = [
        label for label in vocabulary
        if label == ANSWER_END or label.startswith(ANSWER_TOKEN_PREFIX)
    ]
    label_ids = torch.tensor([vocabulary[label] for label in labels], device=device)
    token_of_label = {
        label: tokenizer.token_id(label.removeprefix(ANSWER_TOKEN_PREFIX))
        for label in labels if label != ANSWER_END
    }
    label_of_token = {token: label for label, token in token_of_label.items()}
    token_ids = [token_of_label.get(label) for label in labels]

    records = load_records(args.records, args.count)
    results = []
    skipped = 0
    for index, record in enumerate(records, 1):
        gold_tokens = tokenizer.encode(record["answer"])
        try:
            gold_labels = [label_of_token[token] for token in gold_tokens] + [ANSWER_END]
        except KeyError:
            skipped += 1
            continue
        a = teacher_forced_training_style(state, record, gold_labels)
        b = inference_style_loop(
            state, record, gold_tokens, gold_labels, labels, label_ids, token_ids,
            teacher_forced=True, max_tokens=min(args.max_tokens, len(gold_tokens)),
        )
        row = {
            "question": record["question"],
            "gold": record["answer"],
            "a_accuracy": round(a["accuracy"], 4),
            "a_logprob": round(a["logprob"], 4),
            "b_accuracy": round(b["accuracy"], 4),
            "b_logprob": round(b["logprob"], 4),
            "b_first_divergence": b["first_divergence"],
            "skew": abs(a["accuracy"] - b["accuracy"]) > 1e-6,
        }
        if not args.skip_generation:
            c = inference_style_loop(
                state, record, gold_tokens, gold_labels, labels, label_ids, token_ids,
                teacher_forced=False, max_tokens=args.max_tokens,
            )
            row["completion"] = c["completion"][:120]
        results.append(row)
        line = (
            f"[{index:3}] A acc={a['accuracy']:.3f} lp={a['logprob']:+.2f} | "
            f"B acc={b['accuracy']:.3f} lp={b['logprob']:+.2f} "
            f"div={b['first_divergence']}"
        )
        if not args.skip_generation:
            line += f" | C={row['completion'][:50]!r}"
        print(f"{line} | Q={record['question'][:45]}", flush=True)

    if not results:
        raise ValueError("no in-vocabulary records to diagnose")
    count = len(results)
    mean_a = sum(row["a_accuracy"] for row in results) / count
    mean_b = sum(row["b_accuracy"] for row in results) / count
    skew = sum(row["skew"] for row in results)
    print(
        f"\n{args.checkpoint.name}: {count} records"
        f"{f' ({skipped} skipped out-of-vocabulary)' if skipped else ''}\n"
        f"  teacher-forced accuracy: training-style={mean_a:.3f} "
        f"inference-style={mean_b:.3f} skew-flagged={skew}\n"
        f"  mean gold log-prob:      training-style="
        f"{sum(row['a_logprob'] for row in results)/count:+.3f} "
        f"inference-style={sum(row['b_logprob'] for row in results)/count:+.3f}"
    )
    if args.output:
        args.output.write_text(json.dumps({
            "checkpoint": str(args.checkpoint),
            "records": str(args.records),
            "mean_a_accuracy": mean_a,
            "mean_b_accuracy": mean_b,
            "skew_flagged": skew,
            "results": results,
        }, indent=1), encoding="utf-8")
        print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
