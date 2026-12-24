from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor


def zeropower_via_newtonschulz5(
    gradient: Tensor, steps: int = 5, eps: float = 1e-7,
) -> Tensor:
    """Orthogonalize a 2D matrix with a Newton-Schulz iteration.

    Produces an approximately orthogonal update whose singular values are
    pushed towards 1, which is the core of the Muon optimizer.
    """
    if gradient.ndim != 2:
        raise ValueError(f"expected a 2D matrix, got {gradient.ndim}D")
    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = gradient.size(0) > gradient.size(1)
    x = gradient.float()
    if transposed:
        x = x.mT
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_matrix = x @ x.mT
        b_matrix = b * a_matrix + c * a_matrix @ a_matrix
        x = a * x + b_matrix @ x
    if transposed:
        x = x.mT
    return x.to(gradient.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

    Every parameter keeps only a momentum buffer; no AdamW-style first or
    second moment state is allocated. Parameters with two or more dimensions
    (weight matrices, embeddings) additionally get a Newton-Schulz
    orthogonalization of the update. Vector and scalar parameters (biases,
    scales) cannot be orthogonalized and use the plain momentum update.
    Param groups may carry extra keys such as ``lr_multiplier``; they are
    ignored by the update itself.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self._muon_update(parameter, parameter.grad, group)
        return loss

    def _muon_update(
        self,
        parameter: Tensor,
        gradient: Tensor,
        group: dict[str, Any],
    ) -> None:
        state = self.state[parameter]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(gradient)
        buffer = state["momentum_buffer"]
        buffer.lerp_(gradient, 1 - group["momentum"])
        update = (
            gradient.lerp(buffer, group["momentum"])
            if group["nesterov"] else buffer
        )
        if update.ndim < 2:
            parameter.add_(update, alpha=-group["lr"])
            return
        matrix = update.reshape(update.size(0), -1)
        update = zeropower_via_newtonschulz5(matrix, steps=group["ns_steps"])
        update = update.reshape_as(gradient)
        scale = max(1.0, matrix.size(0) / matrix.size(1)) ** 0.5
        parameter.add_(update, alpha=-group["lr"] * scale)
