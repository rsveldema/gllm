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

    def test_rotary_relations_rotate_instead_of_scaling(self) -> None:
        layer = RelationalGraphLayer(
            hidden_dim=2, num_relations=2, dropout=0.0, rotary_relation_ids=[1],
        )
        with torch.no_grad():
            layer.self_projection.weight.zero_()
            layer.self_projection.bias.zero_()
            layer.relation_weights[0] = torch.eye(2)
            layer.relation_weights[1] = torch.eye(2)
            layer.normalization.weight.fill_(1)
            layer.normalization.bias.zero_()

        node_features = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        edges = {1: torch.tensor([[0], [1]])}
        quarter_turn = layer(node_features, edges, {1: torch.tensor([torch.pi / 2])})
        no_turn = layer(node_features, edges, {1: torch.tensor([0.0])})

        # A rotary payload is an angle multiplier, so it changes direction while
        # preserving length; a scaled payload cannot do that.
        self.assertFalse(torch.allclose(quarter_turn[1], no_turn[1]))
        torch.testing.assert_close(quarter_turn[1].norm(), no_turn[1].norm())

    def test_rotary_relations_require_positional_payloads(self) -> None:
        layer = RelationalGraphLayer(hidden_dim=2, num_relations=1, rotary_relation_ids=[0])
        node_features = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        edges = {0: torch.tensor([[0], [1]])}
        with self.assertRaisesRegex(ValueError, "positional payloads"):
            layer(node_features, edges)

    def test_predictor_marks_every_listed_relation_rotary(self) -> None:
        model = RelationalGraphPredictor(
            vocab_size=4, hidden_dim=4, num_relations=3, num_layers=2,
            rotary_relation_ids=(relation for relation in (0, 2)),
        )
        self.assertEqual([layer.rotary_relation_ids for layer in model.layers],
                         [{0, 2}, {0, 2}])
        with self.assertRaisesRegex(ValueError, "must be in range"):
            RelationalGraphLayer(hidden_dim=2, num_relations=1, rotary_relation_ids=[1])


if __name__ == "__main__":
    unittest.main()
