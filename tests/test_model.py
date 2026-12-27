import unittest

import torch
import torch.nn.functional as F

from gllm import RelationalGraphLayer, RelationalGraphPredictor
from gllm.model import _build_edge_plan, _layer_schedule, _LayerGates, _RelationWeights, _rotate_messages
import pytest

pytestmark = pytest.mark.comprehensive


class RelationalGraphPredictorTests(unittest.TestCase):
    def test_candidate_feedback_reaches_the_token_loss(self) -> None:
        torch.manual_seed(42)
        model = RelationalGraphPredictor(8, 8, 1, qa_enabled=True)
        states = torch.randn(5, 8)
        predictions = torch.tensor([2, 4])
        choices = torch.tensor([[0, 1]])
        slot = group = torch.tensor([0])
        plain, _ = model.decode_answers(states, predictions)
        logits, choices_logits = model.decode_answers(states, predictions, choices, slot, group)
        torch.testing.assert_close(logits[1], plain[1])
        reversed_logits, reversed_choices = model.decode_answers(states, predictions, choices.flip(1), slot, group)
        torch.testing.assert_close(logits, reversed_logits)
        torch.testing.assert_close(choices_logits, reversed_choices.flip(1))
        logits[0, 0].backward()
        self.assertGreater(model.answer_projection.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.candidate_feedback.weight.grad.abs().sum().item(), 0)

    def test_activation_checkpointing_preserves_gradients(self) -> None:
        for device in ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]:
            with self.subTest(device=device):
                settings = {"vocab_size": 8, "hidden_dim": 8, "num_relations": 1, "num_layers": 3, "dropout": 0.1}
                regular = RelationalGraphPredictor(**settings).to(device)
                offloaded = RelationalGraphPredictor(**settings, checkpoint_activations_to_cpu=True).to(device)
                offloaded.load_state_dict(regular.state_dict())
                nodes = torch.tensor([1, 2, 0], device=device)
                edges = {0: torch.tensor([[0, 1], [1, 2]], device=device)}
                torch.manual_seed(7)
                expected = regular(nodes, edges)
                expected.square().sum().backward()
                torch.manual_seed(7)
                actual = offloaded(nodes, edges)
                actual.square().sum().backward()
                torch.testing.assert_close(actual, expected)
                for actual_param, expected_param in zip(offloaded.parameters(), regular.parameters(), strict=True):
                    torch.testing.assert_close(actual_param.grad, expected_param.grad)

    def test_relations_mix_the_same_bases_with_distinct_coefficients(self) -> None:
        layer = RelationalGraphLayer(2, 2, dropout=0.0, relation_bases=2)
        layer.message_normalization = torch.nn.Identity()
        layer.ffn_normalization = torch.nn.Identity()
        with torch.no_grad():
            layer.ffn_value_projection.weight.zero_()
            layer.ffn_value_projection.bias.zero_()
            layer.ffn_gate_projection.weight.zero_()
            layer.ffn_gate_projection.bias.zero_()
            layer.ffn_output_projection.weight.zero_()
            layer.ffn_output_projection.bias.zero_()
            layer.self_projection.weight.zero_()
            layer.self_projection.bias.zero_()
            layer.basis_weights.copy_(torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]]))
            layer.relation_coefficients.copy_(torch.tensor([[2., 1.], [-1., 3.]]))
        nodes = torch.tensor([[1., 0.], [0., 0.], [0., 0.]])
        output = layer(nodes, {0: torch.tensor([[0], [1]]), 1: torch.tensor([[0], [2]])})
        torch.testing.assert_close(output[1:], F.gelu(torch.tensor([[2., 1.], [-1., 3.]])))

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
        self.assertGreater(model.layers[0].basis_weights.grad.abs().sum().item(), 0)
        self.assertGreater(model.layers[0].relation_coefficients.grad.abs().sum().item(), 0)

    def test_weighted_edges_scale_their_messages(self) -> None:
        layer = RelationalGraphLayer(hidden_dim=2, num_relations=1, dropout=0.0)
        layer.message_normalization = torch.nn.Identity()
        layer.ffn_normalization = torch.nn.Identity()
        with torch.no_grad():
            layer.ffn_output_projection.weight.zero_()
            layer.ffn_output_projection.bias.zero_()
            layer.self_projection.weight.zero_()
            layer.self_projection.bias.zero_()
            layer.basis_weights[0] = torch.eye(2)
            layer.relation_coefficients.zero_()
            layer.relation_coefficients[:, 0] = 1

        node_features = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        edges = {0: torch.tensor([[0], [1]])}
        zero_weight = layer(node_features, edges, {0: torch.tensor([0.0])})
        full_weight = layer(node_features, edges, {0: torch.tensor([1.0])})

        self.assertFalse(torch.allclose(zero_weight[1], full_weight[1]))

    def test_relation_weight_function_matches_plain_autograd(self) -> None:
        torch.manual_seed(5)
        coefficients = torch.randn(3, 2, requires_grad=True)
        bases = torch.randn(2, 4, 4, requires_grad=True)
        targets = torch.randn(3, 4, 4)
        weights = _RelationWeights.apply(coefficients, bases)
        loss = sum((weight * target).sum() for weight, target in zip(weights, targets, strict=True))
        loss.backward()

        coefficients_ref = coefficients.detach().clone().requires_grad_()
        bases_ref = bases.detach().clone().requires_grad_()
        weights_ref = (coefficients_ref @ bases_ref.flatten(1)).reshape(3, 4, 4)
        loss_ref = sum(
            (weight * target).sum()
            for weight, target in zip(weights_ref, targets, strict=True)
        )
        loss_ref.backward()
        torch.testing.assert_close(coefficients.grad, coefficients_ref.grad)
        torch.testing.assert_close(bases.grad, bases_ref.grad)

    def test_complete_bipartite_fanout_pools_once_per_source(self) -> None:
        layer = RelationalGraphLayer(
            hidden_dim=2, num_relations=1, dropout=0.0, relation_bases=1,
        )
        layer.message_normalization = torch.nn.Identity()
        layer.ffn_normalization = torch.nn.Identity()
        with torch.no_grad():
            for projection in (
                layer.ffn_value_projection, layer.ffn_gate_projection,
                layer.ffn_output_projection, layer.self_projection,
            ):
                projection.weight.zero_()
                projection.bias.zero_()
            layer.basis_weights[0] = torch.eye(2)
            layer.relation_coefficients.zero_()
            layer.relation_coefficients[:, 0] = 1.0
        nodes = torch.tensor([
            [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
        ])
        edge_index = torch.tensor([[0, 0, 0, 1, 1, 1], [2, 3, 4, 2, 3, 4]])
        edge_weights = torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        plan = _build_edge_plan(
            nodes, edge_index, edge_weights, rotary=False,
        )
        self.assertIsNotNone(plan.broadcast_destinations)
        torch.testing.assert_close(
            plan.broadcast_destinations, torch.tensor([2, 3, 4]),
        )
        output = layer(nodes, {0: edge_index}, {0: edge_weights})
        expected = F.gelu((nodes[0] + 2.0 * nodes[1]) / 2.0)
        torch.testing.assert_close(output[2], expected)
        torch.testing.assert_close(output[3], expected)
        torch.testing.assert_close(output[4], expected)

    def test_rotary_relations_rotate_instead_of_scaling(self) -> None:
        layer = RelationalGraphLayer(
            hidden_dim=2, num_relations=2, dropout=0.0, rotary_relation_ids=[1],
        )
        layer.message_normalization = torch.nn.Identity()
        layer.ffn_normalization = torch.nn.Identity()
        with torch.no_grad():
            layer.ffn_output_projection.weight.zero_()
            layer.ffn_output_projection.bias.zero_()
            layer.self_projection.weight.zero_()
            layer.self_projection.bias.zero_()
            layer.basis_weights[0] = torch.eye(2)
            layer.relation_coefficients.zero_()
            layer.relation_coefficients[:, 0] = 1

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

    def test_each_layer_has_pre_norm_scaled_residuals_and_gated_ffn(self) -> None:
        layer = RelationalGraphLayer(4, 1, dropout=0.0)
        self.assertIsInstance(layer.message_normalization, torch.nn.RMSNorm)
        self.assertIsInstance(layer.ffn_normalization, torch.nn.RMSNorm)
        self.assertEqual(layer.ffn_value_projection.in_features, 4)
        self.assertEqual(layer.ffn_value_projection.out_features, 8)
        self.assertEqual(layer.ffn_gate_projection.out_features, 8)
        self.assertEqual(layer.ffn_output_projection.in_features, 8)
        self.assertEqual(layer.ffn_output_projection.out_features, 4)
        model = RelationalGraphPredictor(
            vocab_size=8, hidden_dim=4, num_relations=1, num_layers=2, dropout=0.0,
        )
        self.assertEqual(model.layers[0].ffn_value_projection.out_features, 8)
        torch.testing.assert_close(
            model.layers[0].graph_residual_scale, torch.tensor(1.0),
        )
        torch.testing.assert_close(model.layers[0].ffn_residual_scale, torch.tensor(1.0))
        expanded = RelationalGraphPredictor(
            vocab_size=8, hidden_dim=4, num_relations=1, num_layers=2,
            dropout=0.0, ffn_multiplier=3,
        )
        self.assertEqual(expanded.layers[0].ffn_value_projection.out_features, 12)
        node_ids = torch.tensor([1, 2, 0])
        edges = {0: torch.tensor([[0, 1], [1, 2]])}
        model(node_ids, edges).sum().backward()
        self.assertGreater(
            model.layers[0].ffn_gate_projection.weight.grad.abs().sum().item(), 0,
        )
        self.assertGreater(
            model.layers[-1].ffn_output_projection.weight.grad.abs().sum().item(), 0,
        )

    def test_readout_scale_does_not_depend_on_depth(self) -> None:
        nodes = torch.tensor([1, 2, 0])
        edges = {0: torch.tensor([[0, 1], [1, 2]])}
        for num_layers in (2, 8, 24):
            with self.subTest(num_layers=num_layers):
                torch.manual_seed(3)
                model = RelationalGraphPredictor(
                    vocab_size=8, hidden_dim=8, num_relations=1,
                    num_layers=num_layers, dropout=0.0,
                )
                with torch.no_grad():
                    features = model.encode(nodes, edges)
                rms = features.pow(2).mean(dim=-1).sqrt()
                torch.testing.assert_close(rms, torch.ones_like(rms))
                for layer in model.layers:
                    torch.testing.assert_close(
                        layer.graph_residual_scale, torch.tensor(1.0),
                    )
                    torch.testing.assert_close(
                        layer.ffn_residual_scale, torch.tensor(1.0),
                    )

    def test_predictor_marks_every_listed_relation_rotary(self) -> None:
        model = RelationalGraphPredictor(
            vocab_size=4, hidden_dim=4, num_relations=3, num_layers=2,
            rotary_relation_ids=(relation for relation in (0, 2)),
        )
        self.assertEqual([layer.rotary_relation_ids for layer in model.layers],
                         [{0, 2}, {0, 2}])
        with self.assertRaisesRegex(ValueError, "must be in range"):
            RelationalGraphLayer(hidden_dim=2, num_relations=1, rotary_relation_ids=[1])


class LayerLoopTests(unittest.TestCase):
    def test_schedule_defaults_to_single_pass(self) -> None:
        self.assertEqual(_layer_schedule(4, None), (0, 1, 2, 3))
        self.assertEqual(_layer_schedule(4, (1, 4, 1)), (0, 1, 2, 3))

    def test_schedule_repeats_the_looped_block(self) -> None:
        self.assertEqual(
            _layer_schedule(5, (2, 4, 3)),
            (0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4),
        )
        self.assertEqual(_layer_schedule(3, (1, 3, 2)), (0, 1, 2, 0, 1, 2))

    def test_schedule_rejects_invalid_specs(self) -> None:
        for spec in ((0, 2, 1), (3, 2, 1), (1, 5, 1), (1, 2, 0), (1, 2), "loop", (1, 2, 1.5)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                _layer_schedule(4, spec)

    def _graph(self) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        nodes = torch.tensor([1, 2, 0, 3])
        edges = {0: torch.tensor([[0, 1, 2], [1, 2, 3]])}
        return nodes, edges

    def test_encode_applies_layers_according_to_schedule(self) -> None:
        model = RelationalGraphPredictor(
            8, 8, 1, num_layers=4, dropout=0.0, layer_loop=(2, 3, 2),
        )
        calls = [0] * 4
        handles = [
            layer.register_forward_hook(
                lambda *args, index=index: calls.__setitem__(index, calls[index] + 1)
            )
            for index, layer in enumerate(model.layers)
        ]
        try:
            model(*self._graph())
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, [1, 2, 2, 1])

    def test_loop_shares_weights_and_preserves_state_dict(self) -> None:
        plain = RelationalGraphPredictor(8, 8, 1, num_layers=4, dropout=0.0)
        looped = RelationalGraphPredictor(
            8, 8, 1, num_layers=4, dropout=0.0, layer_loop=(2, 3, 2),
        )
        looped.load_state_dict(plain.state_dict())
        self.assertEqual(set(looped.state_dict()), set(plain.state_dict()))
        self.assertEqual(
            sum(parameter.numel() for parameter in looped.parameters()),
            sum(parameter.numel() for parameter in plain.parameters()),
        )
        plain.eval()
        looped.eval()
        with torch.no_grad():
            plain_output = plain(*self._graph())
            looped_output = looped(*self._graph())
        self.assertEqual(plain_output.shape, looped_output.shape)
        self.assertFalse(torch.allclose(plain_output, looped_output))

    def test_single_pass_loop_matches_no_loop(self) -> None:
        plain = RelationalGraphPredictor(8, 8, 1, num_layers=4, dropout=0.0)
        looped = RelationalGraphPredictor(
            8, 8, 1, num_layers=4, dropout=0.0, layer_loop=(2, 3, 1),
        )
        looped.load_state_dict(plain.state_dict())
        plain.eval()
        looped.eval()
        with torch.no_grad():
            torch.testing.assert_close(plain(*self._graph()), looped(*self._graph()))

    def test_looped_model_backpropagates_into_shared_layers(self) -> None:
        torch.manual_seed(0)
        model = RelationalGraphPredictor(
            8, 8, 1, num_layers=3, dropout=0.0, layer_loop=(2, 2, 3),
        )
        model(*self._graph()).sum().backward()
        for layer in model.layers:
            self.assertIsNotNone(layer.graph_residual_scale.grad)


class LayerGatesTests(unittest.TestCase):
    def _graph(self) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        nodes = torch.tensor([1, 2, 0, 3])
        edges = {0: torch.tensor([[0, 1, 2], [1, 2, 3]])}
        return nodes, edges

    def test_zero_initialized_gates_are_an_exact_no_op(self) -> None:
        nodes, edges = self._graph()
        for layer_loop in (None, (2, 3, 2)):
            with self.subTest(layer_loop=layer_loop):
                torch.manual_seed(0)
                plain = RelationalGraphPredictor(
                    8, 8, 1, num_layers=4, dropout=0.0, layer_loop=layer_loop,
                )
                gated = RelationalGraphPredictor(
                    8, 8, 1, num_layers=4, dropout=0.0,
                    layer_loop=layer_loop, layer_gates=True,
                )
                missing, unexpected = gated.load_state_dict(plain.state_dict(), strict=False)
                self.assertEqual(unexpected, [])
                self.assertEqual(set(missing), {
                    "layer_gates.gate_weight", "layer_gates.gate_bias",
                    "layer_gates.out_projection.weight", "layer_gates.out_projection.bias",
                })
                plain.eval()
                gated.eval()
                with torch.no_grad():
                    torch.testing.assert_close(plain(nodes, edges), gated(nodes, edges))

    def test_gates_match_hand_computed_mixture_and_exclude_current_input(self) -> None:
        gates = _LayerGates(2, 4)
        with torch.no_grad():
            # Packed rows: (1,0), (2,0), (2,1), (3,0), (3,1), (3,2).
            gates.gate_weight.copy_(torch.tensor([
                [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
                [2.0, 0.0], [0.0, 2.0], [1.0, -1.0],
            ]))
            gates.gate_bias.copy_(torch.tensor([0.5, -0.5, 0.25, 1.0, -1.0, 0.0]))
            gates.out_projection.weight.copy_(torch.eye(2))
            gates.out_projection.bias.zero_()
        history = [
            torch.tensor([[1.0, 2.0], [0.0, 1.0]]),
            torch.tensor([[3.0, 1.0], [1.0, 0.0]]),
            torch.tensor([[0.0, 2.0], [2.0, 2.0]]),
            torch.tensor([[5.0, 5.0], [5.0, 5.0]]),
        ]
        output = gates(3, history)
        # Step 3 reads packed rows 3..5; logits are hand-computed per node.
        logits = torch.tensor([[3.0, 1.0, -2.0], [1.0, -1.0, 0.0]])
        expected_gates = torch.sigmoid(logits)
        expected = (
            expected_gates[:, 0:1] * history[0]
            + expected_gates[:, 1:2] * history[1]
            + expected_gates[:, 2:3] * history[2]
        ) / 3
        torch.testing.assert_close(output, expected)
        # The current sequential input (history[3]) is not gated.
        changed = gates(3, [*history[:3], torch.full((2, 2), 99.0)])
        torch.testing.assert_close(output, changed)
        # Step 1 uses its own packed row (1, 0) = row 0.
        first = gates(1, history[:2])
        first_gate = torch.sigmoid(torch.tensor([1.5, 0.5]))
        torch.testing.assert_close(first, first_gate.unsqueeze(1) * history[0])

    def test_gates_address_a_specific_prior_step(self) -> None:
        gates = _LayerGates(2, 5)
        with torch.no_grad():
            gates.gate_weight.zero_()
            gates.gate_bias.fill_(-1000.0)
            gates.gate_bias[8] = 1000.0  # pair (step 4, prior 2)
            gates.gate_bias[2] = 1000.0  # pair (step 2, prior 1)
            gates.out_projection.weight.copy_(torch.eye(2))
            gates.out_projection.bias.zero_()
        history = [torch.full((3, 2), float(position)) for position in range(5)]
        # Saturated gates select exactly one prior position; the mean over
        # priors divides by the step index.
        torch.testing.assert_close(gates(4, history), history[2] / 4)
        torch.testing.assert_close(gates(2, history[:3]), history[1] / 2)

    def test_gates_reject_invalid_steps_and_history(self) -> None:
        gates = _LayerGates(2, 4)
        history = [torch.zeros(3, 2) for _ in range(4)]
        with self.assertRaisesRegex(ValueError, "no prior residuals"):
            gates(0, history[:1])
        with self.assertRaisesRegex(ValueError, "no prior residuals"):
            gates(4, history)
        with self.assertRaisesRegex(ValueError, "one residual per executed step"):
            gates(2, history)

    def test_looped_schedule_gives_each_iteration_its_own_gates(self) -> None:
        model = RelationalGraphPredictor(
            8, 8, 1, num_layers=3, dropout=0.0,
            layer_loop=(2, 2, 3), layer_gates=True,
        )
        # Schedule (0, 1, 1, 1, 2) runs five steps, so the packed lower
        # triangle holds 5 * 4 / 2 = 10 (step, prior) gate pairs; the three
        # executions of layer 1 occupy distinct history positions.
        self.assertEqual(model.layer_schedule, (0, 1, 1, 1, 2))
        self.assertEqual(tuple(model.layer_gates.gate_weight.shape), (10, 8))
        model(*self._graph()).sum().backward()
        self.assertIsNotNone(model.layer_gates.out_projection.weight.grad)

    def test_gates_grow_from_zero_initialization(self) -> None:
        torch.manual_seed(0)
        model = RelationalGraphPredictor(
            8, 8, 1, num_layers=3, dropout=0.0, layer_gates=True,
        )
        nodes, edges = self._graph()
        model(nodes, edges).sum().backward()
        # The zero-initialized output projection blocks gradient into the
        # gates until it moves away from zero itself.
        self.assertGreater(
            model.layer_gates.out_projection.weight.grad.abs().sum().item(), 0,
        )
        self.assertEqual(model.layer_gates.gate_weight.grad.abs().sum().item(), 0)
        model.zero_grad()
        with torch.no_grad():
            model.layer_gates.out_projection.weight.normal_(std=0.1)
        model(nodes, edges).sum().backward()
        self.assertGreater(model.layer_gates.gate_weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.layer_gates.gate_bias.grad.abs().sum().item(), 0)

    def test_gates_preserve_gradients_under_activation_checkpointing(self) -> None:
        for device in ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]:
            with self.subTest(device=device):
                settings = {
                    "vocab_size": 8, "hidden_dim": 8, "num_relations": 1,
                    "num_layers": 3, "dropout": 0.1, "layer_gates": True,
                }
                regular = RelationalGraphPredictor(**settings).to(device)
                offloaded = RelationalGraphPredictor(
                    **settings, checkpoint_activations_to_cpu=True,
                ).to(device)
                offloaded.load_state_dict(regular.state_dict())
                nodes = torch.tensor([1, 2, 0], device=device)
                edges = {0: torch.tensor([[0, 1], [1, 2]], device=device)}
                torch.manual_seed(7)
                expected = regular(nodes, edges)
                expected.square().sum().backward()
                torch.manual_seed(7)
                actual = offloaded(nodes, edges)
                actual.square().sum().backward()
                torch.testing.assert_close(actual, expected)
                for actual_param, expected_param in zip(
                    offloaded.parameters(), regular.parameters(), strict=True,
                ):
                    torch.testing.assert_close(actual_param.grad, expected_param.grad)

    def test_layer_gates_must_be_a_boolean(self) -> None:
        with self.assertRaisesRegex(ValueError, "layer_gates must be a boolean"):
            RelationalGraphPredictor(8, 8, 1, layer_gates=1)


if __name__ == "__main__":
    unittest.main()
