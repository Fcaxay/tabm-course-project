"""
Implement the module.
"""

from __future__ import annotations

import torch

from tabm_project.model import make_model


def test_tabm_output_shapes() -> None:
    """
    Test tabm output shapes.
    """
    torch.manual_seed(0)
    model = make_model(
        "tabm",
        n_num_features=3,
        cat_cardinalities=[2],
        d_out=4,
        n_blocks=1,
        d_block=8,
        dropout=0.0,
        k=4,
    )
    x_num = torch.randn(5, 3)
    x_cat = torch.randint(0, 2, (5, 1))
    output = model(x_num, x_cat)
    assert output.shape == (5, 4, 4)
    assert model.k == 4


def test_mlp_output_shape() -> None:
    """
    Test mlp output shape.
    """
    model = make_model(
        "mlp",
        n_num_features=3,
        cat_cardinalities=[2],
        d_out=4,
        n_blocks=1,
        d_block=8,
        dropout=0.0,
    )
    x_num = torch.randn(5, 3)
    x_cat = torch.randint(0, 2, (5, 1))
    output = model(x_num, x_cat)
    assert output.shape == (5, 4)


def test_tabm_has_gradients() -> None:
    """
    Test tabm has gradients.
    """
    torch.manual_seed(0)
    model = make_model(
        "tabm",
        n_num_features=3,
        cat_cardinalities=[],
        d_out=2,
        n_blocks=1,
        d_block=8,
        dropout=0.0,
        k=3,
    )
    x_num = torch.randn(4, 3)
    output = model(x_num)
    target = torch.tensor([0, 1, 0, 1]).repeat_interleave(3)
    loss = torch.nn.functional.cross_entropy(output.reshape(12, 2), target)
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters()]
    assert any(grad is not None and grad.abs().sum() > 0 for grad in grads)
