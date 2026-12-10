import unittest

import torch
import torch.nn.functional as F

from gllm import RelationalGraphLayer, RelationalGraphPredictor
from gllm.model import _rotate_messages


class RelationalGraphPredictorTests(unittest.TestCase):
    def test_rotary_messages_use_offset_and_preserve_unpaired_channel(self) -> None:
        messages = torch.tensor([[1.0, 0.0, 7.0], [1.0, 0.0, 7.0]])
        rotated = _rotate_messages(messages, torch.tensor([0.0, torch.pi / 2]))
        torch.testing.assert_close(rotated, torch.tensor([[1.0, 0.0, 7.0], [0.0, 1.0, 7.0]]))

    def test_masked_node_prediction_backpropagates_through_edges(self) -> None:
        model = RelationalGraphPredictor(
            vocab_size=8,
            hidden_dim=12,
            num_relations=2,
            num_layers=2,
            dropout=0.0,
        )
        node_ids = torch.tensor([1, 2, 0])
        edges = {
            0: torch.tensor([[0, 1], [2, 2]]),
            1: torch.tensor([[2], [0]]),
        }
        edge_weights = {
            0: torch.tensor([0.9, 0.1]),
            1: torch.tensor([1.0]),
        }

        logits = model(node_ids, edges, edge_weights)
        loss = F.cross_entropy(logits[2].unsqueeze(0), torch.tensor([3]))
        loss.backward()

        self.assertEqual(logits.shape, (3, 8))
        self.assertIsNotNone(model.layers[0].relation_weights.grad)
        self.assertGreater(model.layers[0].relation_weights.grad.abs().sum().item(), 0)

    def test_weighted_edges_scale_their_messages(self) -> None:
        layer = RelationalGraphLayer(hidden_dim=2, num_relations=1, dropout=0.0)
        with torch.no_grad():
            layer.self_projection.weight.zero_()
            layer.self_projection.bias.zero_()
            layer.relation_weights[0] = torch.eye(2)
            layer.normalization.weight.fill_(1)
            layer.normalization.bias.zero_()

        node_features = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        edges = {0: torch.tensor([[0], [1]])}
        zero_weight = layer(node_features, edges, {0: torch.tensor([0.0])})
        full_weight = layer(node_features, edges, {0: torch.tensor([1.0])})

        self.assertFalse(torch.allclose(zero_weight[1], full_weight[1]))


if __name__ == "__main__":
    unittest.main()
