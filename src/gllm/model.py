from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from math import sqrt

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


def _build_edge_plan(
    node_features: Tensor,
    edge_index: Tensor,
    edge_weights: Tensor | None,
    *,
    rotary: bool,
) -> _EdgePlan:
    source, destination = edge_index
    unique_sources, inverse = torch.unique(source, return_inverse=True)
    if edge_weights is not None:
        inverse_weights = edge_weights.new_empty((unique_sources.shape[0],))
        inverse_weights.scatter_(0, inverse, edge_weights)
        if torch.equal(inverse_weights[inverse], edge_weights):
            unique_destinations, inverse_destinations = torch.unique(
                destination, return_inverse=True,
            )
            num_edges = source.shape[0]
            if (
                num_edges == unique_sources.shape[0] * unique_destinations.shape[0]
                and num_edges > unique_sources.shape[0] + unique_destinations.shape[0]
            ):
                pairs = inverse * unique_destinations.shape[0] + inverse_destinations
                if torch.unique(pairs).numel() == num_edges:
                    cosine = sine = None
                    if rotary:
                        cosine, sine = _rotation_tables(
                            inverse_weights, node_features.shape[-1],
                        )
                    return _EdgePlan(
                        unique_sources,
                        cosine=cosine,
                        sine=sine,
                        source_weights=inverse_weights,
                        broadcast_destinations=unique_destinations,
                    )
    cosine = sine = None
    if rotary:
        assert edge_weights is not None
        cosine, sine = _rotation_tables(edge_weights, node_features.shape[-1])
    inv_degree = node_features.new_zeros(node_features.shape[0]).index_add(
        0, destination, node_features.new_ones(destination.shape[0]),
    ).clamp_min_(1).reciprocal_()
    return _EdgePlan(unique_sources, inverse, cosine, sine, inv_degree)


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
        self.dropout = nn.Dropout(dropout)
        for basis in self.basis_weights:
            nn.init.xavier_uniform_(basis)
        nn.init.normal_(self.relation_coefficients, std=1 / sqrt(relation_bases))

    def forward(
        self,
        node_features: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
        edge_plans: Mapping[int, _EdgePlan] | None = None,
    ) -> Tensor:
        if node_features.ndim != 2:
            raise ValueError("node_features must have shape [num_nodes, hidden_dim]")

        num_nodes, hidden_dim = node_features.shape
        if hidden_dim != self.basis_weights.shape[1]:
            raise ValueError("node_features has the wrong hidden dimension")

        normalized_features = self.message_normalization(node_features)
        aggregated = torch.zeros_like(node_features)
        bases = self.basis_weights.flatten(1)
        for relation_id, edge_index in edge_index_by_relation.items():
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
            weight = (self.relation_coefficients[relation_id] @ bases).reshape(hidden_dim, hidden_dim)
            transformed = (
                normalized_features[plan.unique_sources] @ weight
            ).to(node_features.dtype)
            if plan.broadcast_destinations is not None:
                # A complete bipartite fan-out gives every destination the same
                # pooled relation message, so compute it once for all of them.
                if edge_weights is not None:
                    if rotary:
                        assert plan.cosine is not None and plan.sine is not None
                        transformed = _apply_rotation(
                            transformed, plan.cosine, plan.sine,
                        )
                    else:
                        assert plan.source_weights is not None
                        transformed = transformed * plan.source_weights.unsqueeze(-1)
                broadcast = transformed.sum(dim=0, keepdim=True) / plan.unique_sources.shape[0]
                destinations = plan.broadcast_destinations
                aggregated = aggregated.index_add(
                    0, destinations, broadcast.expand(destinations.shape[0], -1),
                )
                continue
            assert plan.inverse is not None and plan.inv_degree is not None
            messages = transformed[plan.inverse]
            if edge_weights is not None:
                if rotary:
                    # The payload is the source node's position, not a scale.
                    if plan.cosine is None or plan.sine is None:
                        messages = _rotate_messages(messages, edge_weights)
                    else:
                        messages = _apply_rotation(messages, plan.cosine, plan.sine)
                else:
                    messages = messages * edge_weights.unsqueeze(-1)
            relation_sum = torch.zeros_like(node_features).index_add(0, destination, messages)
            aggregated = aggregated + relation_sum * plan.inv_degree.unsqueeze(-1)

        update = self.self_projection(normalized_features) + aggregated
        hidden = node_features + self.graph_residual_scale * self.dropout(F.gelu(update))
        ffn_input = self.ffn_normalization(hidden)
        ffn_value = self.ffn_value_projection(ffn_input)
        ffn_gate = F.silu(self.ffn_gate_projection(ffn_input))
        ffn_output = self.ffn_output_projection(self.dropout(ffn_value * ffn_gate))
        return hidden + self.ffn_residual_scale * self.dropout(ffn_output)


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
        max_copy_candidates: int = 128,
        max_copy_contexts: int = COPY_CONTEXT_BUCKETS,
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
        # Residual streams grow with depth; normalize the readout so every
        # layer count presents the heads with the same feature scale.
        self.output_normalization = nn.RMSNorm(hidden_dim, elementwise_affine=False)
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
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
    ) -> Tensor:
        if node_ids.ndim != 1:
            raise ValueError("node_ids must have shape [num_nodes]")

        features = self.node_embedding(node_ids)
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
            )
        checkpoint_layers = self.checkpoint_activations_to_cpu and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if checkpoint_layers:
                offload = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if features.is_cuda else nullcontext()
                )
                with offload:
                    features = checkpoint(
                        layer, features, edge_index_by_relation, edge_weight_by_relation,
                        edge_plans, use_reentrant=False,
                    )
            else:
                features = layer(
                    features, edge_index_by_relation, edge_weight_by_relation, edge_plans,
                )
        return self.output_normalization(features)

    def forward(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
    ) -> Tensor:
        return self.output_projection(self.encode(node_ids, edge_index_by_relation, edge_weight_by_relation))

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
