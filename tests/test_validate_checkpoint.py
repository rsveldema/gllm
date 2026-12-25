import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from validate_checkpoint import validate_checkpoint

pytestmark = pytest.mark.smoke


def test_validate_all_relation_layers():
    bases = torch.stack((torch.eye(2), torch.tensor([[0., 1.], [1., 0.]])))
    coefficients = torch.eye(2)
    parameters = {
        f"layers.{layer}.{name}": tensor.clone()
        for layer in range(2)
        for name, tensor in (("basis_weights", bases), ("relation_coefficients", coefficients))
    }
    checkpoint = {
        "model_state_dict": parameters,
        "config": {"layers": 2, "relation_bases": 2, "hidden_dim": 2},
        "relations": {"first": 0, "second": 1},
    }
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.pt"
        torch.save(checkpoint, path)
        with redirect_stdout(io.StringIO()) as output:
            assert validate_checkpoint(path)
        assert "OK layer 1: basis rank 2/2" in output.getvalue()
        assert "OK layer 2: basis rank 2/2" in output.getvalue()

        parameters["layers.0.basis_weights"][1] = -bases[0]
        parameters["layers.1.relation_coefficients"][1] = coefficients[0]
        torch.save(checkpoint, path)
        with redirect_stdout(io.StringIO()) as output:
            assert not validate_checkpoint(path)
        assert "FAIL layer 1: basis rank 1/2, max |cosine| 1.000000" in output.getvalue()
        assert "FAIL layer 2: basis rank 2/2" in output.getvalue()
        assert "coefficient rank 1/2" in output.getvalue()

        parameters["layers.0.basis_weights"][0, 0, 0] = float("nan")
        del parameters["layers.1.relation_coefficients"]
        torch.save(checkpoint, path)
        with redirect_stdout(io.StringIO()) as output:
            assert not validate_checkpoint(path)
        assert "FAIL layer 1: non-finite relation tensors" in output.getvalue()
        assert "FAIL layer 2: missing relation tensors" in output.getvalue()
