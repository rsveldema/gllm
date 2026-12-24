import unittest

import torch

from gllm.muon import Muon, zeropower_via_newtonschulz5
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


class MuonTests(unittest.TestCase):
    def test_matrix_parameters_get_orthogonalized_momentum_updates(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(32, 32))
        optimizer = Muon([parameter], lr=0.1)
        parameter.grad = torch.randn(32, 32)
        before = parameter.detach().clone()
        optimizer.step()
        self.assertFalse(torch.allclose(before, parameter.detach()))
        self.assertIn("momentum_buffer", optimizer.state[parameter])

    def test_vector_parameters_use_plain_momentum_without_adamw_state(self) -> None:
        parameter = torch.nn.Parameter(torch.randn(8))
        optimizer = Muon([parameter], lr=0.1)
        parameter.grad = torch.randn(8)
        before = parameter.detach().clone()
        optimizer.step()
        self.assertFalse(torch.allclose(before, parameter.detach()))
        self.assertEqual(set(optimizer.state[parameter]), {"momentum_buffer"})

    def test_no_adamw_only_state_is_allocated_for_any_parameter(self) -> None:
        layer = torch.nn.Linear(8, 4)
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


if __name__ == "__main__":
    unittest.main()
