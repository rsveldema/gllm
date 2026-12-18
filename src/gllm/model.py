from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

COPY_CONTEXT_BUCKETS = 65536


def _rotate_messages(messages: Tensor, offsets: Tensor) -> Tensor:
    width = messages.shape[-1]
    paired_width = width - width % 2
    frequencies = 10000.0 ** (
        -torch.arange(0, paired_width, 2, device=messages.device, dtype=torch.float32) / width
    )
    angles = offsets.float().unsqueeze(-1) * frequencies
    cosine, sine = angles.cos().to(messages.dtype), angles.sin().to(messages.dtype)
    even = messages[:, :paired_width:2]
    odd = messages[:, 1:paired_width:2]
    rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(1)
    return torch.cat((rotated, messages[:, paired_width:]), dim=-1)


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
            if not 0 <= relation_id < self.num_relations:
                raise ValueError(f"relation id {relation_id} is out of range")
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError("each edge index must have shape [2, num_edges]")
            if edge_index.dtype != torch.long:
                raise ValueError("edge indices must use torch.long")
            if edge_index.device != node_features.device:
                raise ValueError("edge indices and node features must be on the same device")

            source, destination = edge_index
            weight = (self.relation_coefficients[relation_id] @ bases).reshape(hidden_dim, hidden_dim)
            messages = (normalized_features[source] @ weight).to(node_features.dtype)
            edge_weights = (
                None
                if edge_weight_by_relation is None
                else edge_weight_by_relation.get(relation_id)
            )
            if relation_id in self.rotary_relation_ids and edge_weights is None:
                raise ValueError("rotary edges require positional payloads")
            if edge_weights is not None:
                if edge_weights.ndim != 1 or edge_weights.shape[0] != source.shape[0]:
                    raise ValueError("edge weights must have shape [num_edges]")
                if not edge_weights.is_floating_point():
                    raise ValueError("edge weights must use a floating-point dtype")
                if edge_weights.dtype != node_features.dtype:
                    raise ValueError("edge weights and node features must use the same dtype")
                if edge_weights.device != node_features.device:
                    raise ValueError("edge weights and node features must be on the same device")
                if not torch.isfinite(edge_weights).all() or (edge_weights < 0).any():
                    raise ValueError("edge weights must be finite and non-negative")
                if relation_id in self.rotary_relation_ids:
                    # The payload is the source node's position, not a scale.
                    messages = _rotate_messages(messages, edge_weights)
                else:
                    messages = messages * edge_weights.unsqueeze(-1)
            relation_sum = torch.zeros_like(node_features).index_add(0, destination, messages)
            degree = node_features.new_zeros(num_nodes).index_add(
                0, destination, node_features.new_ones(destination.shape[0])
            )
            aggregated = aggregated + relation_sum / degree.clamp_min(1).unsqueeze(-1)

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
        residual_scale = 1 / sqrt(2 * num_layers)
        self.layers = nn.ModuleList(
            RelationalGraphLayer(
                hidden_dim, num_relations, dropout,
                rotary_relation_ids=rotary_ids, relation_bases=relation_bases,
                ffn_multiplier=ffn_multiplier, residual_scale=residual_scale,
            )
            for _ in range(num_layers)
        )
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
                        use_reentrant=False,
                    )
            else:
                features = layer(features, edge_index_by_relation, edge_weight_by_relation)
        return features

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
