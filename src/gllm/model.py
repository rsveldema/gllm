from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from math import sqrt
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

COPY_CONTEXT_BUCKETS = 65536


def _rotation_tables(offsets: Tensor, width: int) -> tuple[Tensor, Tensor]:
    paired_width = width - width % 2
    frequencies = 10000.0 ** (
        -torch.arange(0, paired_width, 2, device=offsets.device, dtype=torch.float32) / width
    )
    angles = offsets.float().unsqueeze(-1) * frequencies
    return angles.cos(), angles.sin()


def _apply_rotation(messages: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    paired_width = cosine.shape[-1] * 2
    cosine = cosine.to(messages.dtype)
    sine = sine.to(messages.dtype)
    even = messages[:, :paired_width:2]
    odd = messages[:, 1:paired_width:2]
    rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(1)
    return torch.cat((rotated, messages[:, paired_width:]), dim=-1)


def _rotate_messages(messages: Tensor, offsets: Tensor) -> Tensor:
    cosine, sine = _rotation_tables(offsets, messages.shape[-1])
    return _apply_rotation(messages, cosine, sine)


def _validate_relation_edges(
    node_features: Tensor,
    num_relations: int,
    relation_id: int,
    edge_index: Tensor,
    edge_weights: Tensor | None,
    *,
    rotary: bool,
) -> None:
    if not 0 <= relation_id < num_relations:
        raise ValueError(f"relation id {relation_id} is out of range")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("each edge index must have shape [2, num_edges]")
    if edge_index.dtype != torch.long:
        raise ValueError("edge indices must use torch.long")
    if edge_index.device != node_features.device:
        raise ValueError("edge indices and node features must be on the same device")
    if rotary and edge_weights is None:
        raise ValueError("rotary edges require positional payloads")
    if edge_weights is not None:
        if edge_weights.ndim != 1 or edge_weights.shape[0] != edge_index.shape[1]:
            raise ValueError("edge weights must have shape [num_edges]")
        if not edge_weights.is_floating_point():
            raise ValueError("edge weights must use a floating-point dtype")
        if edge_weights.dtype != node_features.dtype:
            raise ValueError("edge weights and node features must use the same dtype")
        if edge_weights.device != node_features.device:
            raise ValueError("edge weights and node features must be on the same device")
        if not torch.isfinite(edge_weights).all() or (edge_weights < 0).any():
            raise ValueError("edge weights must be finite and non-negative")


@dataclass(frozen=True)
class _EdgePlan:
    """Edge layout and rotary tables reused by every layer of one encode call."""

    unique_sources: Tensor
    inverse: Tensor | None = None
    cosine: Tensor | None = None
    sine: Tensor | None = None
    inv_degree: Tensor | None = None
    source_weights: Tensor | None = None
    broadcast_destinations: Tensor | None = None
    source_components: Tensor | None = None
    destination_components: Tensor | None = None
    source_counts: Tensor | None = None
    scale_weights: bool = True
    scale_degree: bool = True


class _RelationWeights(torch.autograd.Function):
    """Builds per-relation transforms once and backpropagates in one batch."""

    @staticmethod
    def forward(
        ctx: Any, coefficients: Tensor, bases: Tensor,
    ) -> tuple[Tensor, ...]:
        ctx.save_for_backward(coefficients, bases)
        weights = (coefficients @ bases.flatten(1)).reshape(
            coefficients.shape[0], *bases.shape[1:],
        )
        return tuple(weights.unbind(0))

    @staticmethod
    def backward(
        ctx: Any, *grad_weights: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        coefficients, bases = ctx.saved_tensors
        if all(gradient is None for gradient in grad_weights) or coefficients.shape[0] == 0:
            return torch.zeros_like(coefficients), torch.zeros_like(bases)
        if any(gradient is None for gradient in grad_weights):
            grad = torch.zeros(
                (coefficients.shape[0], *bases.shape[1:]),
                dtype=coefficients.dtype, device=coefficients.device,
            )
            for index, gradient in enumerate(grad_weights):
                if gradient is not None:
                    grad[index] = gradient.to(grad.dtype)
        else:
            grad = torch.stack(grad_weights)
            if grad.dtype != coefficients.dtype:
                grad = grad.to(coefficients.dtype)
        flat_grad = grad.reshape(coefficients.shape[0], -1)
        bases_flat = bases.flatten(1)
        grad_coefficients = flat_grad @ bases_flat.t()
        grad_bases = (coefficients.t() @ flat_grad).reshape_as(bases)
        return grad_coefficients, grad_bases


class _GatherTransforms(torch.autograd.Function):
    """Applies all relation source transforms with one shared input gradient."""

    @staticmethod
    def forward(
        ctx: Any, node_features: Tensor, *inputs: Tensor,
    ) -> tuple[Tensor, ...]:
        outputs = []
        selected_tensors = []
        weight_tensors = []
        index_tensors = []
        for offset in range(0, len(inputs), 2):
            indices = inputs[offset]
            weight = inputs[offset + 1]
            selected = node_features[indices]
            outputs.append(selected @ weight)
            selected_tensors.append(selected)
            weight_tensors.append(weight)
            index_tensors.append(indices)
        ctx.input_shape = node_features.shape
        ctx.input_dtype = node_features.dtype
        ctx.input_device = node_features.device
        ctx.save_for_backward(*selected_tensors, *weight_tensors, *index_tensors)
        return tuple(outputs)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        count = len(grad_outputs)
        selected_tensors = saved[:count]
        weight_tensors = saved[count:2 * count]
        index_tensors = saved[2 * count:]
        grad_input = torch.zeros(
            ctx.input_shape, dtype=ctx.input_dtype, device=ctx.input_device,
        )
        grad_arguments: list[Tensor | None] = [grad_input]
        for selected, weight, indices, grad_output in zip(
            selected_tensors, weight_tensors, index_tensors, grad_outputs,
            strict=True,
        ):
            if grad_output is None:
                grad_arguments.extend((None, None))
                continue
            working = (
                grad_output
                if grad_output.dtype == weight.dtype
                else grad_output.to(weight.dtype)
            )
            grad_selected = working @ weight.t()
            grad_weight = (
                selected.to(working.dtype).t() @ working
                if weight.requires_grad
                else None
            )
            grad_input.index_add_(0, indices, grad_selected.to(grad_input.dtype))
            grad_arguments.extend((None, grad_weight))
        return tuple(grad_arguments)


def _node_components(
    node_features: Tensor, graph_sizes: Sequence[int] | None,
) -> tuple[Tensor, int]:
    num_nodes = node_features.shape[0]
    if graph_sizes is None:
        return node_features.new_zeros(num_nodes, dtype=torch.long), 1
    sizes = tuple(graph_sizes)
    if (
        not sizes
        or any(type(size) is not int or size <= 0 for size in sizes)
        or sum(sizes) != num_nodes
    ):
        raise ValueError("graph_sizes must be positive integers summing to the node count")
    device = node_features.device
    counts = torch.tensor(sizes, dtype=torch.long, device=device)
    component_ids = torch.repeat_interleave(
        torch.arange(len(sizes), dtype=torch.long, device=device), counts,
    )
    return component_ids, len(sizes)


def _build_edge_plan(
    node_features: Tensor,
    edge_index: Tensor,
    edge_weights: Tensor | None,
    *,
    rotary: bool,
    node_components: Tensor | None = None,
    num_components: int = 1,
) -> _EdgePlan:
    source, destination = edge_index
    unique_sources, inverse = torch.unique(source, return_inverse=True)
    skip_weight_scale = (
        edge_weights is not None
        and not rotary
        and not edge_weights.requires_grad
        and bool(torch.all(edge_weights == 1))
    )
    num_edges = source.shape[0]
    if num_edges > unique_sources.shape[0] + 1 and num_edges > 2 * unique_sources.shape[0]:
        unique_destinations, inverse_destinations = torch.unique(
            destination, return_inverse=True,
        )
        if num_edges > unique_sources.shape[0] + unique_destinations.shape[0]:
            if node_components is None:
                node_components = node_features.new_zeros(
                    node_features.shape[0], dtype=torch.long,
                )
            source_components = node_components[unique_sources]
            destination_components = node_components[unique_destinations]
            source_counts = torch.bincount(
                source_components, minlength=num_components,
            )
            destination_counts = torch.bincount(
                destination_components, minlength=num_components,
            )
            edge_counts = torch.bincount(
                node_components[source], minlength=num_components,
            )
            structurally_bipartite = (
                torch.equal(node_components[source], node_components[destination])
                and torch.equal(edge_counts, source_counts * destination_counts)
            )
            if structurally_bipartite:
                pairs = inverse * unique_destinations.shape[0] + inverse_destinations
                structurally_bipartite = torch.unique(pairs).numel() == num_edges
            if structurally_bipartite:
                source_weights = None
                if edge_weights is not None and not skip_weight_scale:
                    inverse_weights = edge_weights.new_empty((unique_sources.shape[0],))
                    inverse_weights.scatter_(0, inverse, edge_weights)
                    if torch.equal(inverse_weights[inverse], edge_weights):
                        source_weights = inverse_weights
                    else:
                        structurally_bipartite = False
                if structurally_bipartite:
                    cosine = sine = None
                    if rotary:
                        assert source_weights is not None
                        cosine, sine = _rotation_tables(
                            source_weights, node_features.shape[-1],
                        )
                    return _EdgePlan(
                        unique_sources,
                        cosine=cosine,
                        sine=sine,
                        source_weights=source_weights,
                        broadcast_destinations=unique_destinations,
                        source_components=source_components,
                        destination_components=destination_components,
                        source_counts=source_counts,
                        scale_weights=not skip_weight_scale,
                    )
    cosine = sine = None
    if rotary:
        assert edge_weights is not None
        cosine, sine = _rotation_tables(edge_weights, node_features.shape[-1])
    inv_degree = node_features.new_zeros(node_features.shape[0]).index_add(
        0, destination, node_features.new_ones(destination.shape[0]),
    ).clamp_min_(1).reciprocal_()
    scale_degree = bool(torch.any(inv_degree != 1))
    return _EdgePlan(
        unique_sources, inverse, cosine, sine, inv_degree,
        scale_weights=not skip_weight_scale, scale_degree=scale_degree,
    )


class RelationalGraphLayer(nn.Module):
    """Aggregates node features over fixed, labeled, directed edges.

    Relations listed in ``rotary_relation_ids`` carry a positional payload in
    their edge weight.  Their messages are rotated by that payload instead of
    scaled, which lets a prediction slot tell two source tokens apart when
    they would otherwise average into an unordered bag. A residual feed-forward
    network refines each node after message passing.
    """

    def __init__(
        self, hidden_dim: int, num_relations: int, dropout: float = 0.1, *,
        rotary_relation_ids: Iterable[int] = (),
        relation_bases: int = 8,
        ffn_multiplier: int = 2,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_relations <= 0:
            raise ValueError("num_relations must be positive")
        if type(relation_bases) is not int or relation_bases < 1:
            raise ValueError("relation_bases must be a positive integer")
        if type(ffn_multiplier) is not int or ffn_multiplier < 1:
            raise ValueError("ffn_multiplier must be a positive integer")
        if not 0.0 < residual_scale <= 1.0:
            raise ValueError("residual_scale must be in (0, 1]")

        self.num_relations = num_relations
        self.rotary_relation_ids = frozenset(rotary_relation_ids)
        if not all(0 <= relation_id < num_relations for relation_id in self.rotary_relation_ids):
            raise ValueError("rotary relation ids must be in range")
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.basis_weights = nn.Parameter(torch.empty(relation_bases, hidden_dim, hidden_dim))
        self.relation_coefficients = nn.Parameter(torch.empty(num_relations, relation_bases))
        self.message_normalization = nn.RMSNorm(hidden_dim)
        expanded_dim = hidden_dim * ffn_multiplier
        self.ffn_value_projection = nn.Linear(hidden_dim, expanded_dim)
        self.ffn_gate_projection = nn.Linear(hidden_dim, expanded_dim)
        self.ffn_output_projection = nn.Linear(expanded_dim, hidden_dim)
        self.ffn_normalization = nn.RMSNorm(hidden_dim)
        self.graph_residual_scale = nn.Parameter(torch.tensor(residual_scale))
        self.ffn_residual_scale = nn.Parameter(torch.tensor(residual_scale))
        self.dropout = nn.Dropout(dropout, inplace=True)
        for basis in self.basis_weights:
            nn.init.xavier_uniform_(basis)
        nn.init.normal_(self.relation_coefficients, std=1 / sqrt(relation_bases))

    def forward(
        self,
        node_features: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
        edge_plans: Mapping[int, _EdgePlan] | None = None,
        active_relation_ids: Tensor | None = None,
    ) -> Tensor:
        if node_features.ndim != 2:
            raise ValueError("node_features must have shape [num_nodes, hidden_dim]")

        num_nodes, hidden_dim = node_features.shape
        if hidden_dim != self.basis_weights.shape[1]:
            raise ValueError("node_features has the wrong hidden dimension")

        normalized_features = self.message_normalization(node_features)
        aggregated = torch.zeros_like(node_features)
        bases = self.basis_weights.flatten(1)
        active_weights = None
        if (
            active_relation_ids is not None
            and active_relation_ids.shape[0] == len(edge_index_by_relation)
            and active_relation_ids.shape[0] > 0
        ):
            coefficients = self.relation_coefficients[active_relation_ids]
            if torch.is_grad_enabled():
                active_weights = _RelationWeights.apply(coefficients, self.basis_weights)
            else:
                weight_stack = (coefficients @ bases).reshape(-1, hidden_dim, hidden_dim)
                active_weights = weight_stack.unbind(0)
        resolved = []
        for position, (relation_id, edge_index) in enumerate(edge_index_by_relation.items()):
            source, destination = edge_index
            edge_weights = (
                None
                if edge_weight_by_relation is None
                else edge_weight_by_relation.get(relation_id)
            )
            rotary = relation_id in self.rotary_relation_ids
            plan = None if edge_plans is None else edge_plans.get(relation_id)
            if plan is None:
                _validate_relation_edges(
                    node_features, self.num_relations, relation_id,
                    edge_index, edge_weights, rotary=rotary,
                )
                plan = _build_edge_plan(
                    node_features, edge_index, edge_weights, rotary=rotary,
                )
            weight = (
                active_weights[position]
                if active_weights is not None
                else (self.relation_coefficients[relation_id] @ bases).reshape(
                    hidden_dim, hidden_dim,
                )
            )
            resolved.append((
                source, destination, edge_weights, rotary, plan, weight,
            ))
        if resolved:
            if torch.is_grad_enabled():
                gather_inputs: list[Tensor] = []
                for _source, _destination, _edge_weights, _rotary, plan, weight in resolved:
                    gather_inputs.extend((plan.unique_sources, weight))
                transformed_all = _GatherTransforms.apply(normalized_features, *gather_inputs)
            else:
                transformed_all = tuple(
                    normalized_features[plan.unique_sources] @ weight
                    for _source, _destination, _edge_weights, _rotary, plan, weight in resolved
                )
        else:
            transformed_all = ()
        for (
            (source, destination, edge_weights, rotary, plan, _weight),
            transformed,
        ) in zip(resolved, transformed_all, strict=True):
            transformed = transformed.to(node_features.dtype)
            if plan.broadcast_destinations is not None:
                # Complete bipartite components share one pooled relation
                # message per component, computed once instead of per edge.
                if edge_weights is not None:
                    if rotary:
                        assert plan.cosine is not None and plan.sine is not None
                        transformed = _apply_rotation(
                            transformed, plan.cosine, plan.sine,
                        )
                    elif plan.scale_weights:
                        assert plan.source_weights is not None
                        transformed = transformed * plan.source_weights.unsqueeze(-1)
                assert (
                    plan.source_components is not None
                    and plan.destination_components is not None
                    and plan.source_counts is not None
                )
                component_messages = transformed.new_zeros(
                    (plan.source_counts.shape[0], hidden_dim),
                ).index_add_(0, plan.source_components, transformed)
                component_messages = component_messages / (
                    plan.source_counts.clamp_min(1).unsqueeze(-1).to(component_messages.dtype)
                )
                aggregated.index_add_(
                    0, plan.broadcast_destinations,
                    component_messages[plan.destination_components],
                )
                continue
            assert plan.inverse is not None
            messages = transformed[plan.inverse]
            if edge_weights is not None:
                if rotary:
                    # The payload is the source node's position, not a scale.
                    if plan.cosine is None or plan.sine is None:
                        messages = _rotate_messages(messages, edge_weights)
                    else:
                        messages = _apply_rotation(messages, plan.cosine, plan.sine)
                elif plan.scale_weights:
                    messages = messages * edge_weights.unsqueeze(-1)
            if plan.scale_degree:
                assert plan.inv_degree is not None
                messages = messages * plan.inv_degree[destination].unsqueeze(-1)
            aggregated.index_add_(0, destination, messages)

        update = self.self_projection(normalized_features) + aggregated
        hidden = node_features + self.graph_residual_scale * self.dropout(F.gelu(update))
        ffn_input = self.ffn_normalization(hidden)
        ffn_value = self.ffn_value_projection(ffn_input)
        ffn_gate = F.silu(self.ffn_gate_projection(ffn_input))
        ffn_output = self.ffn_output_projection(self.dropout(ffn_value * ffn_gate))
        return hidden + self.ffn_residual_scale * self.dropout(ffn_output)


def _layer_schedule(
    num_layers: int, layer_loop: tuple[int, int, int] | None,
) -> tuple[int, ...]:
    """Expand a loop spec into the 0-based layer indices ``encode`` applies.

    ``layer_loop`` is ``(start, end, passes)`` with 1-based inclusive layer
    numbers: layers start..end run ``passes`` times in total and every other
    layer runs once, re-using the same module weights on each pass. ``None``
    runs every layer exactly once.
    """
    if layer_loop is None:
        return tuple(range(num_layers))
    if (
        not isinstance(layer_loop, (tuple, list))
        or len(layer_loop) != 3
        or any(type(value) is not int for value in layer_loop)
    ):
        raise ValueError("layer_loop must be (start, end, passes) integers or None")
    start, end, passes = layer_loop
    if not 1 <= start <= end <= num_layers:
        raise ValueError(
            f"layer_loop must satisfy 1 <= start <= end <= num_layers ({num_layers})"
        )
    if passes <= 0:
        raise ValueError("layer_loop passes must be a positive integer")
    block = tuple(range(start - 1, end))
    return (*range(start - 1), *block * passes, *range(end, num_layers))


class _LayerGates(nn.Module):
    """Per-node learned gates mixing prior step residuals into a step's input.

    History is indexed by execution step rather than layer index, so when
    ``layer_loop`` repeats a block every iteration occupies its own position
    and a later step can gate one specific prior iteration. Each (step, prior)
    pair owns a linear gate over the prior residual; the sigmoid-gated priors
    are averaged and passed through a zero-initialized output projection, so
    the path starts as an exact no-op and training grows it from zero.
    """

    def __init__(self, hidden_dim: int, num_steps: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        self.num_steps = num_steps
        # Pair (step, prior) with 0 <= prior < step is packed at row
        # step * (step - 1) // 2 + prior; only the lower triangle exists.
        pairs = num_steps * (num_steps - 1) // 2
        self.gate_weight = nn.Parameter(torch.empty(pairs, hidden_dim))
        self.gate_bias = nn.Parameter(torch.zeros(pairs))
        self.out_projection = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.gate_weight, std=1 / sqrt(hidden_dim))
        nn.init.zeros_(self.out_projection.weight)
        nn.init.zeros_(self.out_projection.bias)

    def forward(self, step: int, history: list[Tensor]) -> Tensor:
        """Return the gated prior mixture to add to step ``step``'s input.

        ``history`` holds one residual per executed step, starting with the
        node embedding, so ``history[step]`` is the current sequential input.
        The gates cover the ``step`` strict priors and exclude that input.
        """
        if not 1 <= step < self.num_steps:
            raise ValueError(f"step {step} has no prior residuals to gate")
        if len(history) != step + 1:
            raise ValueError(
                "history must hold one residual per executed step, "
                "including the current input",
            )
        start = step * (step - 1) // 2
        priors = history[:step]
        weight = self.gate_weight[start:start + step]
        bias = self.gate_bias[start:start + step]
        logits = torch.stack([
            prior @ weight[index] + bias[index]
            for index, prior in enumerate(priors)
        ], dim=1)
        gates = torch.sigmoid(logits)
        mixed = sum(
            gates[:, index:index + 1] * prior
            for index, prior in enumerate(priors)
        ) / step
        return self.out_projection(mixed)


class RelationalGraphPredictor(nn.Module):
    """Predicts a vocabulary item at each node after relational message passing."""

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_relations: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        qa_enabled: bool = False,
        *,
        rotary_relation_ids: Iterable[int] = (),
        relation_bases: int = 8,
        ffn_multiplier: int = 2,
        checkpoint_activations_to_cpu: bool = False,
        max_copy_candidates: int = 256,
        max_copy_contexts: int = COPY_CONTEXT_BUCKETS,
        layer_loop: tuple[int, int, int] | None = None,
        layer_gates: bool = False,
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if max_copy_candidates <= 0:
            raise ValueError("max_copy_candidates must be positive")
        if max_copy_contexts <= 0:
            raise ValueError("max_copy_contexts must be positive")
        if type(layer_gates) is not bool:
            raise ValueError("layer_gates must be a boolean")
        self.checkpoint_activations_to_cpu = checkpoint_activations_to_cpu

        self.node_embedding = nn.Embedding(vocab_size, hidden_dim)
        # Materialize once so a one-shot iterable is not consumed by the first layer.
        rotary_ids = frozenset(rotary_relation_ids)
        self.layers = nn.ModuleList(
            RelationalGraphLayer(
                hidden_dim, num_relations, dropout,
                rotary_relation_ids=rotary_ids, relation_bases=relation_bases,
                ffn_multiplier=ffn_multiplier,
            )
            for _ in range(num_layers)
        )
        self.layer_schedule = _layer_schedule(num_layers, layer_loop)
        self.layer_gates = (
            _LayerGates(hidden_dim, len(self.layer_schedule)) if layer_gates else None
        )
        # Residual streams grow with depth; normalize the readout so every
        # layer count presents the heads with the same feature scale.
        self.output_normalization = nn.RMSNorm(hidden_dim, elementwise_affine=False)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        # Scores whether an answer token should be kept in the bounded memory.
        self.memory_write_head = nn.Linear(hidden_dim, 1)
        # Start-of-identifier and mid-identifier pointer decisions have very
        # different candidate sets: a start sees every source identifier, while
        # a continuation is restricted to identifiers sharing the visible prefix.
        self.copy_start_head = nn.Linear(hidden_dim, max_copy_candidates)
        self.copy_continuation_head = nn.Linear(hidden_dim, max_copy_candidates)
        self.copy_context_head = nn.Embedding(max_copy_contexts, max_copy_candidates)
        for head in (self.copy_start_head, self.copy_continuation_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.copy_context_head.weight)
        self.answer_projection = nn.Linear(hidden_dim, 1) if qa_enabled else None
        self.candidate_feedback = nn.Linear(hidden_dim, hidden_dim, bias=False) if qa_enabled else None

    def encode(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
        *,
        graph_sizes: Sequence[int] | None = None,
    ) -> Tensor:
        if node_ids.ndim != 1:
            raise ValueError("node_ids must have shape [num_nodes]")

        features = self.node_embedding(node_ids)
        components, num_components = _node_components(features, graph_sizes)
        rotary_ids = self.layers[0].rotary_relation_ids
        edge_plans = {}
        for relation_id, edge_index in edge_index_by_relation.items():
            edge_weights = (
                None
                if edge_weight_by_relation is None
                else edge_weight_by_relation.get(relation_id)
            )
            rotary = relation_id in rotary_ids
            _validate_relation_edges(
                features, self.layers[0].num_relations, relation_id,
                edge_index, edge_weights, rotary=rotary,
            )
            edge_plans[relation_id] = _build_edge_plan(
                features, edge_index, edge_weights, rotary=rotary,
                node_components=components if graph_sizes is not None else None,
                num_components=num_components,
            )
        active_relation_ids = torch.tensor(
            list(edge_index_by_relation), dtype=torch.long, device=features.device,
        )
        checkpoint_layers = self.checkpoint_activations_to_cpu and self.training and torch.is_grad_enabled()
        # One residual per executed step; looped iterations occupy distinct
        # positions so the gates can address a specific prior iteration.
        history = [features]
        for step, index in enumerate(self.layer_schedule):
            layer = self.layers[index]
            current = history[-1]
            if self.layer_gates is not None and step > 0:
                current = current + self.layer_gates(step, history)
            if checkpoint_layers:
                offload = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if current.is_cuda else nullcontext()
                )
                with offload:
                    current = checkpoint(
                        layer, current, edge_index_by_relation, edge_weight_by_relation,
                        edge_plans, active_relation_ids, use_reentrant=False,
                    )
            else:
                current = layer(
                    current, edge_index_by_relation, edge_weight_by_relation,
                    edge_plans, active_relation_ids,
                )
            history.append(current)
        return self.output_normalization(history[-1])

    def forward(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
        *,
        graph_sizes: Sequence[int] | None = None,
    ) -> Tensor:
        return self.output_projection(self.encode(
            node_ids, edge_index_by_relation, edge_weight_by_relation,
            graph_sizes=graph_sizes,
        ))

    def decode_answers(
        self,
        features: Tensor,
        prediction_nodes: Tensor,
        candidate_nodes: Tensor | None = None,
        candidate_slots: Tensor | None = None,
        candidate_groups: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        predictions = features[prediction_nodes]
        scores = None
        if self.answer_projection is not None and candidate_nodes is not None:
            candidate_states = features[candidate_nodes]
            scores = self.answer_projection(candidate_states).squeeze(-1)
            probabilities = scores.float().softmax(dim=-1).to(candidate_states.dtype)
            summary = (candidate_states * probabilities.unsqueeze(-1)).sum(dim=1)
            assert self.candidate_feedback is not None
            assert candidate_slots is not None and candidate_groups is not None
            feedback = self.candidate_feedback(summary).to(predictions.dtype)
            predictions = predictions.index_add(0, candidate_slots, feedback[candidate_groups])
        return self.output_projection(predictions), scores
