from collections.abc import Iterable, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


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
    they would otherwise average into an unordered bag.
    """

    def __init__(
        self, hidden_dim: int, num_relations: int, dropout: float = 0.1, *,
        rotary_relation_ids: Iterable[int] = (),
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_relations <= 0:
            raise ValueError("num_relations must be positive")

        self.num_relations = num_relations
        self.rotary_relation_ids = frozenset(rotary_relation_ids)
        if not all(0 <= relation_id < num_relations for relation_id in self.rotary_relation_ids):
            raise ValueError("rotary relation ids must be in range")
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.relation_weights = nn.Parameter(
            torch.empty(num_relations, hidden_dim, hidden_dim)
        )
        self.normalization = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.relation_weights)

    def forward(
        self,
        node_features: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
    ) -> Tensor:
        if node_features.ndim != 2:
            raise ValueError("node_features must have shape [num_nodes, hidden_dim]")

        num_nodes, hidden_dim = node_features.shape
        if hidden_dim != self.relation_weights.shape[1]:
            raise ValueError("node_features has the wrong hidden dimension")

        aggregated = torch.zeros_like(node_features)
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
            messages = (node_features[source] @ self.relation_weights[relation_id]).to(node_features.dtype)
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

        update = self.self_projection(node_features) + aggregated
        return self.normalization(node_features + self.dropout(F.gelu(update)))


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
    ) -> None:
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.node_embedding = nn.Embedding(vocab_size, hidden_dim)
        # Materialize once so a one-shot iterable is not consumed by the first layer.
        rotary_ids = frozenset(rotary_relation_ids)
        self.layers = nn.ModuleList(
            RelationalGraphLayer(hidden_dim, num_relations, dropout,
                                 rotary_relation_ids=rotary_ids)
            for _ in range(num_layers)
        )
        self.output_projection = nn.Linear(hidden_dim, vocab_size)
        self.answer_projection = nn.Linear(hidden_dim, 1) if qa_enabled else None

    def encode(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
    ) -> Tensor:
        if node_ids.ndim != 1:
            raise ValueError("node_ids must have shape [num_nodes]")

        features = self.node_embedding(node_ids)
        for layer in self.layers:
            features = layer(features, edge_index_by_relation, edge_weight_by_relation)
        return features

    def forward(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor] | None = None,
    ) -> Tensor:
        return self.output_projection(self.encode(node_ids, edge_index_by_relation, edge_weight_by_relation))

    def answer_scores(
        self,
        node_ids: Tensor,
        edge_index_by_relation: Mapping[int, Tensor],
        edge_weight_by_relation: Mapping[int, Tensor],
        candidates: Tensor,
    ) -> Tensor:
        if self.answer_projection is None:
            raise ValueError("the model has no question-answering head")
        features = self.encode(node_ids, edge_index_by_relation, edge_weight_by_relation)
        return self.answer_projection(features[candidates]).squeeze(-1)
