import copy
import unittest

import torch

from gllm.muon import Muon, zeropower_via_newtonschulz5
from gllm.model import RelationalGraphPredictor
from train import (
    COPY_CONTEXT_LEARNING_RATE_MULTIPLIER,
    COPY_POINTER_LEARNING_RATE_MULTIPLIER,
    build_optimizer,
)
import pytest

pytestmark = pytest.mark.smoke


class ZeropowerTests(unittest.TestCase):
    def test_newtonschulz_produces_approximately_orthogonal_matrix(self) -> None:
        torch.manual_seed(0)
        gradient = torch.randn(64, 32)
        update = zeropower_via_newtonschulz5(gradient)
        self.assertEqual(update.shape, gradient.shape)
        singular_values = torch.linalg.svdvals(update)
        self.assertTrue(
            bool(((singular_values > 0.5) & (singular_values < 1.5)).all()),
            singular_values,
        )

    def test_newtonschulz_rejects_non_matrix_input(self) -> None:
        with self.assertRaises(ValueError):
            zeropower_via_newtonschulz5(torch.randn(4))

    def test_relation_bases_are_orthogonalized_independently(self) -> None:
        gradients = torch.stack([torch.randn(8, 8), 0.01 * torch.randn(8, 8), torch.zeros(8, 8)])
        expected = torch.stack([zeropower_via_newtonschulz5(matrix) for matrix in gradients])
        torch.testing.assert_close(zeropower_via_newtonschulz5(gradients), expected)


class MuonTests(unittest.TestCase):
    def test_matrix_parameters_get_orthogonalized_momentum_updates(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(32, 32))
        optimizer = Muon([parameter], lr=0.1)
        parameter.grad = torch.randn(32, 32)
        before = parameter.detach().clone()
        optimizer.step()
        self.assertFalse(torch.allclose(before, parameter.detach()))
        self.assertIn("momentum_buffer", optimizer.state[parameter])

    def test_vector_parameters_use_adamw_state(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(8))
        optimizer = Muon([{"params": [parameter], "use_muon": False}], lr=0.1)
        parameter.grad = torch.randn(8)
        before = parameter.detach().clone()
        optimizer.step()
        self.assertFalse(torch.allclose(before, parameter.detach()))
        self.assertEqual(set(optimizer.state[parameter]), {"step", "exp_avg", "exp_avg_sq"})

    def test_no_adamw_state_is_allocated_for_hidden_matrix(self) -> None:
        layer = torch.nn.Linear(8, 4, bias=False)
        optimizer = Muon(layer.parameters(), lr=0.1)
        layer(torch.randn(2, 8)).sum().backward()
        optimizer.step()
        self.assertTrue(optimizer.state)
        for state in optimizer.state.values():
            self.assertEqual(set(state), {"momentum_buffer"})

    def test_higher_dimensional_parameters_keep_their_shape(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(4, 8, 8))
        optimizer = Muon([parameter], lr=0.1)
        parameter.grad = torch.randn(4, 8, 8)
        optimizer.step()
        self.assertEqual(parameter.shape, (4, 8, 8))

    def test_state_dict_round_trip_restores_momentum(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(16, 16))
        optimizer = Muon([parameter], lr=0.1)
        parameter.grad = torch.randn(16, 16)
        optimizer.step()
        snapshot = optimizer.state_dict()

        resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
        resumed = Muon([resumed_parameter], lr=0.1)
        resumed.load_state_dict(snapshot)
        resumed_parameter.grad = torch.randn(16, 16)
        resumed.step()
        self.assertIn("momentum_buffer", resumed.state[resumed_parameter])

    def test_param_group_extra_keys_are_tolerated(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(4, 4))
        optimizer = Muon([{"params": [parameter], "lr": 0.1, "lr_multiplier": 10.0}])
        parameter.grad = torch.randn(4, 4)
        optimizer.step()
        self.assertEqual(optimizer.param_groups[0]["lr_multiplier"], 10.0)

    def test_graph_optimizer_routes_copy_embeddings_and_heads_to_adamw(self) -> None:
        model = RelationalGraphPredictor(vocab_size=32, hidden_dim=8, num_relations=4,
                                         num_layers=2, max_copy_candidates=8, max_copy_contexts=512)
        optimizer = build_optimizer(model, "muon", 0.0003, 0.02)
        groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
        self.assertEqual(len(groups), len(list(model.parameters())))
        for name, parameter in model.named_parameters():
            expected_muon = name.startswith("layers.") and parameter.ndim >= 2 and not name.endswith(".relation_coefficients")
            self.assertEqual(groups[id(parameter)]["use_muon"], expected_muon, name)
        muon_group = next(group for group in optimizer.param_groups if group["use_muon"])
        self.assertEqual(muon_group["lr"], 0.02)
        adamw_rates = sorted(
            group["lr"] for group in optimizer.param_groups if not group["use_muon"]
        )
        self.assertEqual(adamw_rates, sorted({
            0.0003,
            0.0003 * COPY_POINTER_LEARNING_RATE_MULTIPLIER,
            0.0003 * COPY_CONTEXT_LEARNING_RATE_MULTIPLIER,
        }))

        context = model.copy_context_head.weight
        reference = torch.nn.Parameter(context.detach().clone())
        adamw = torch.optim.AdamW([reference], lr=0.09)
        context.grad = torch.zeros_like(context)
        context.grad[7, 2] = 0.01
        reference.grad = context.grad.clone()
        optimizer.step()
        adamw.step()
        torch.testing.assert_close(context, reference)
        self.assertLess(float(context.detach().abs().max()), 0.1)

    def test_hybrid_state_and_scheduler_resume(self) -> None:
        matrix = torch.nn.Parameter(torch.randn(8, 8))
        vector = torch.nn.Parameter(torch.randn(8))

        def optimizer_for(matrix, vector):
            return Muon([{"params": [matrix]}, {"params": [vector], "use_muon": False}], lr=0.01)

        optimizer = optimizer_for(matrix, vector)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=0.5)
        for parameter in (matrix, vector):
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        scheduler.step(1.0)
        scheduler.step(2.0)
        resumed_matrix = torch.nn.Parameter(matrix.detach().clone())
        resumed_vector = torch.nn.Parameter(vector.detach().clone())
        resumed = optimizer_for(resumed_matrix, resumed_vector)
        resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        self.assertEqual([group["lr"] for group in resumed.param_groups], [0.005, 0.005])
        for parameter in (matrix, vector, resumed_matrix, resumed_vector):
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        resumed.step()
        torch.testing.assert_close(matrix, resumed_matrix)
        torch.testing.assert_close(vector, resumed_vector)

    def test_old_muon_optimizer_layout_is_rejected(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(8, 8))
        optimizer = Muon([parameter])
        old_state = optimizer.state_dict()
        del old_state["param_groups"][0]["use_muon"]
        with self.assertRaisesRegex(ValueError, "Incompatible Muon optimizer layout"):
            optimizer.load_state_dict(old_state)


if __name__ == "__main__":
    unittest.main()
