from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor


def zeropower_via_newtonschulz5(
    gradient: Tensor, steps: int = 5, eps: float = 1e-7,
) -> Tensor:
    """Orthogonalize matrices independently over their last two dimensions.

    Produces an approximately orthogonal update whose singular values are
    pushed towards 1, which is the core of the Muon optimizer.
    """
    if gradient.ndim < 2:
        raise ValueError(f"expected matrix dimensions, got {gradient.ndim}D")
    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = gradient.size(-2) > gradient.size(-1)
    x = gradient.float()
    if transposed:
        x = x.mT
    x = x / (torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        a_matrix = x @ x.mT
        b_matrix = b * a_matrix + c * a_matrix @ a_matrix
        x = a * x + b_matrix @ x
    if transposed:
        x = x.mT
    return x.to(gradient.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

    Hidden transformation matrices use momentum and Newton-Schulz updates.
    Groups with ``use_muon=False`` use AdamW for embeddings, heads, and
    other parameters. Both updates share the optimizer state and learning
    rate groups exposed to the scheduler.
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
            use_muon=True,
        )
        super().__init__(params, defaults)
        adamw_groups = [group for group in self.param_groups if not group["use_muon"]]
        self._adamw = torch.optim.AdamW(adamw_groups) if adamw_groups else None
        if self._adamw is not None:
            for group, adamw_group in zip(adamw_groups, self._adamw.param_groups, strict=True):
                group.update(adamw_group)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_groups = state_dict["param_groups"]
        if [group.get("use_muon") for group in saved_groups] != [
            group["use_muon"] for group in self.param_groups
        ]:
            raise ValueError("Incompatible Muon optimizer layout; start a fresh training run.")
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if not group["use_muon"]:
                continue
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self._muon_update(parameter, parameter.grad, group)
        if self._adamw is not None:
            # Use the outer optimizer's current groups and state, including
            # learning rate changes and state restored from a snapshot.
            self._adamw.param_groups = [group for group in self.param_groups if not group["use_muon"]]
            self._adamw.state = self.state
            self._adamw.step()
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
        update = zeropower_via_newtonschulz5(update, steps=group["ns_steps"])
        scale = max(1.0, update.size(-2) / update.size(-1)) ** 0.5
        parameter.add_(update, alpha=-group["lr"] * scale)
