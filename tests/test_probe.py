import numpy as np
import torch

from cml.memory import delta_step, read, reference_step


def test_prewrite_query_and_padding_clock():
    matrix = torch.zeros(1, 1, dtype=torch.float64)
    key = torch.ones(1, dtype=matrix.dtype)
    matrix = delta_step(matrix, key, key, 1, 1, 1)
    assert read(matrix, key).item() == 1
    matrix = delta_step(matrix, key, key, 0, .5, 0)
    assert read(matrix, key).item() == .5
    torch.testing.assert_close(delta_step(matrix, key, key, 0, 0, 0, valid=False), matrix)


def test_rectangular_batched_step():
    matrix = torch.arange(12, dtype=torch.float64).reshape(2, 2, 3)
    key = torch.tensor([[0., 1., 0.], [1., 0., 0.]], dtype=matrix.dtype)
    value = torch.tensor([[1., 2.], [3., 4.]], dtype=matrix.dtype)
    action = torch.tensor([0., 1.], dtype=matrix.dtype)
    actual = delta_step(matrix, key, value, action, .97, .5)
    expected = [reference_step(m.numpy(), k.numpy(), v.numpy(), a.item(), .97, .5)
                for m, k, v, a in zip(matrix, key, value, action)]
    np.testing.assert_allclose(actual.numpy(), expected)
