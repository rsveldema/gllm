from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def validate_relation_layer(
    layer: int,
    bases: torch.Tensor,
    coefficients: torch.Tensor,
    expected_bases: int,
    hidden_dim: int,
    relations: int,
) -> bool:
    label = f"layer {layer + 1}"
    if bases.shape != (expected_bases, hidden_dim, hidden_dim) or coefficients.shape != (relations, expected_bases):
        print(f"  FAIL {label}: unexpected relation tensor shapes {tuple(bases.shape)}, {tuple(coefficients.shape)}")
        return False
    if not torch.isfinite(bases).all() or not torch.isfinite(coefficients).all():
        print(f"  FAIL {label}: non-finite relation tensors")
        return False

    # Accumulate the Gram matrix from every basis element in double precision,
    # keeping the temporary allocations bounded even for wide models.
    flattened = bases.flatten(1)
    gram = torch.zeros((expected_bases, expected_bases), dtype=torch.float64)
    for start in range(0, flattened.size(1), 262_144):
        block = flattened[:, start:start + 262_144].double()
        gram += block @ block.T

    norms = gram.diag().sqrt()
    nonzero = bool((norms > 0).all())
    safe_norms = norms.clamp_min(1e-30)
    cosine = gram / (safe_norms[:, None] * safe_norms[None, :])
    basis_rank = int(torch.linalg.matrix_rank(cosine, rtol=1e-8, hermitian=True))
    cosine.fill_diagonal_(0)
    max_cosine = float(cosine.abs().max())

    coefficient_matrix = coefficients.float()
    coefficient_rank = int(torch.linalg.matrix_rank(coefficient_matrix))
    expected_rank = min(coefficient_matrix.shape)
    singular_values = torch.linalg.svdvals(coefficient_matrix)
    ratio = float(singular_values[-1] / singular_values[0]) if singular_values[0] > 0 else 0.0
    passed = nonzero and basis_rank == expected_bases and max_cosine < 0.999 and coefficient_rank == expected_rank
    print(
        f"  {'OK' if passed else 'FAIL'} {label}: basis rank {basis_rank}/{expected_bases}, "
        f"max |cosine| {max_cosine:.6f}, coefficient rank {coefficient_rank}/{expected_rank}, "
        f"singular min/max {ratio:.6f}"
    )
    return passed


def validate_checkpoint(path: Path) -> bool:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("not a GLLM checkpoint")
    parameters = checkpoint.get("model_state_dict")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("missing or empty model_state_dict")

    parameter_count = 0
    invalid_count = 0
    for name, parameter in parameters.items():
        if not isinstance(parameter, torch.Tensor):
            raise ValueError(f"{name}: expected a parameter tensor")
        parameter_count += parameter.numel()
        nonfinite = (~torch.isfinite(parameter)).sum().item()
        if nonfinite:
            invalid_count += nonfinite
            print(f"  {name}: {nonfinite:,} non-finite values (NaN or infinity)")

    config = checkpoint["config"]
    num_layers = config["layers"]
    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError("invalid configured layer count")
    print(f"Checking {path}: {num_layers} graph layers")
    relation_ok = True
    for layer in range(num_layers):
        bases = parameters.get(f"layers.{layer}.basis_weights")
        coefficients = parameters.get(f"layers.{layer}.relation_coefficients")
        if bases is None or coefficients is None:
            print(f"  FAIL layer {layer + 1}: missing relation tensors")
            relation_ok = False
            continue
        if not validate_relation_layer(
            layer, bases, coefficients, config["relation_bases"], config["hidden_dim"], len(checkpoint["relations"]),
        ):
            relation_ok = False

    if invalid_count:
        print(f"FAIL {path}: {invalid_count:,} / {parameter_count:,} non-finite values")
        return False
    print(f"{'OK' if relation_ok else 'FAIL'} {path}: all {parameter_count:,} parameter values are finite; "
          f"relation checks {'passed' if relation_ok else 'failed'}")
    return relation_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Check model parameters, relation basis independence and coefficient rank.")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for path in args.checkpoints:
        try:
            if not validate_checkpoint(path):
                failed = True
        except Exception as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
