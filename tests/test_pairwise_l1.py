"""
``kernelkit.pairwise_l1`` against ``torch.cdist(x, x, p=1)``, forward and backward, on every available device.
"""

from __future__ import annotations

import pytest
import torch

import kernelkit
from kernelkit import _cmake_ops
from tests.conftest import requires_cuda

SHAPES = [
    pytest.param((1, 1, 1), id="single-token"),
    pytest.param((3, 7, 5), id="few-small-items"),
    pytest.param((64, 16, 32), id="many-small-items"),
    pytest.param((65, 33, 7), id="odd-sizes"),
    pytest.param((64, 64, 128), id="backward-exactly-48KB"),
    pytest.param((64, 64, 129), id="backward-over-48KB"),
    pytest.param((64, 96, 130), id="forward-over-48KB"),
    pytest.param((2, 300, 260), id="few-large-items"),
    pytest.param((1, 600, 3), id="many-tokens"),
    pytest.param((2, 2, 1000), id="long-tokens"),
    pytest.param((64, 40, 32), id="warp-rows-shared"),
    pytest.param((2, 70, 96), id="warp-rows-global"),
    pytest.param((2, 5, 256), id="few-tokens"),
]
DTYPES = [torch.float32, torch.float64]


def _tokens(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(shape, generator=generator, dtype=torch.float64).to(device, dtype)


def _reference_backward(grad: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The gradient written out: ``sum_j (g[i,j] + g[j,i]) * sign(x[i,c] - x[j,c])``, in float64."""
    grad, x = grad.double(), x.double()
    rows = [torch.einsum("bj,bjc->bc", grad[:, i] + grad[:, :, i], (x[:, i : i + 1] - x).sign()) for i in range(x.shape[1])]
    return torch.stack(rows, dim=1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_forward_matches_cdist(device: torch.device, shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    x = _tokens(shape, device, dtype)

    out = kernelkit.pairwise_l1(x)

    assert out.dtype == dtype
    assert out.device == x.device
    # Both round a sum of up to 1000 terms, in different orders.
    torch.testing.assert_close(out, torch.cdist(x, x, p=1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_backward_matches_cdist_and_the_formula(device: torch.device, shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    x = _tokens(shape, device, dtype).requires_grad_()
    out = kernelkit.pairwise_l1(x)
    # Not symmetric, so using only one of g[i,j] and g[j,i] shows.
    grad = torch.randn_like(out)

    (ours,) = torch.autograd.grad(out, x, grad)
    (cdist,) = torch.autograd.grad(torch.cdist(x, x, p=1), x, grad)

    # The sum over j cancels, so the error scales with its terms rather than with the result.
    atol = 1e-12 if dtype == torch.float64 else 1e-3
    assert ours.dtype == dtype
    torch.testing.assert_close(ours, cdist, rtol=1e-5, atol=atol)
    torch.testing.assert_close(ours.double(), _reference_backward(grad, x.detach()), rtol=1e-5, atol=atol)


@pytest.mark.parametrize("shape", [(2, 5, 3), (64, 3, 2)])
def test_gradcheck(device: torch.device, shape: tuple[int, int, int]) -> None:
    # Distinct multiples of 0.1, so no finite difference crosses a kink
    count = shape[0] * shape[1] * shape[2]
    order = torch.randperm(count, generator=torch.Generator().manual_seed(0))
    x = (order.double() * 0.1).reshape(shape).to(device).requires_grad_()

    assert torch.autograd.gradcheck(kernelkit.pairwise_l1, (x,))


@pytest.mark.parametrize("batch", [2, 64])
def test_output_is_symmetric_with_a_zero_diagonal(device: torch.device, batch: int) -> None:
    out = kernelkit.pairwise_l1(_tokens((batch, 20, 9), device))

    assert torch.equal(out, out.mT)
    assert not out.diagonal(dim1=1, dim2=2).any()


@pytest.mark.parametrize("batch", [2, 64])
def test_equal_coordinates_get_no_gradient(device: torch.device, batch: int) -> None:
    x = torch.ones(batch, 6, 4, device=device, requires_grad=True)

    kernelkit.pairwise_l1(x).sum().backward()

    assert x.grad is not None
    assert not x.grad.any()


@pytest.mark.parametrize("batch", [2, 64])
def test_nan_and_inf(device: torch.device, batch: int) -> None:
    x = _tokens((batch, 6, 4), device)
    x[0, 1, 2] = float("nan")
    x[1, 3, 0] = float("inf")
    x.requires_grad_()

    out = kernelkit.pairwise_l1(x)
    (grad,) = torch.autograd.grad(out, x, torch.ones_like(out))

    torch.testing.assert_close(out, torch.cdist(x, x, p=1), equal_nan=True)
    # A NaN coordinate takes no part in the gradient, and an infinite one is simply the largest.
    assert torch.isfinite(grad).all()
    assert grad[0, 1, 2] == 0
    assert grad[1, 3, 0] == 2 * 5


@pytest.mark.parametrize("batch", [2, 64])
def test_non_contiguous_input_and_gradient(device: torch.device, batch: int) -> None:
    x = _tokens((batch, 9, 12), device).mT.requires_grad_()
    out = kernelkit.pairwise_l1(x)
    grad = torch.randn_like(out).mT

    (ours,) = torch.autograd.grad(out, x, grad)

    torch.testing.assert_close(out, torch.cdist(x, x, p=1))
    torch.testing.assert_close(ours.double(), _reference_backward(grad, x.detach()), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("shape", [(0, 4, 3), (2, 0, 3), (2, 4, 0)])
def test_empty(device: torch.device, shape: tuple[int, int, int]) -> None:
    x = torch.empty(shape, device=device, requires_grad=True)

    out = kernelkit.pairwise_l1(x)
    out.sum().backward()

    assert torch.equal(out, torch.zeros(shape[0], shape[1], shape[1], device=device))
    assert x.grad is not None
    assert x.grad.shape == x.shape


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_runs_in_float32(device: torch.device, dtype: torch.dtype) -> None:
    x = _tokens((4, 8, 5), device, dtype).requires_grad_()

    out = kernelkit.pairwise_l1(x)
    out.sum().backward()

    torch.testing.assert_close(out, torch.cdist(x.float(), x.float(), p=1))
    assert out.dtype == torch.float32
    assert x.grad is not None
    assert x.grad.dtype == dtype


def test_second_derivative_is_refused(device: torch.device) -> None:
    x = _tokens((1, 3, 2), device).requires_grad_()
    (grad,) = torch.autograd.grad(kernelkit.pairwise_l1(x).square().sum(), x, create_graph=True)

    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.sum().backward()


def test_invalid_input(device: torch.device) -> None:
    with pytest.raises(RuntimeError, match="3-D"):
        kernelkit.pairwise_l1(torch.zeros(4, 3, device=device))
    with pytest.raises(RuntimeError, match="float32 or float64"):
        kernelkit.pairwise_l1(torch.zeros(1, 4, 3, device=device, dtype=torch.int64))


def test_invalid_gradient(device: torch.device) -> None:
    x = torch.zeros(2, 4, 3, device=device)
    with pytest.raises(RuntimeError, match=r"must be \(B, N, N\)"):
        _cmake_ops.ops.pairwise_l1_backward(torch.zeros(2, 4, 3, device=device), x)
    with pytest.raises(RuntimeError, match="share a dtype"):
        _cmake_ops.ops.pairwise_l1_backward(torch.zeros(2, 4, 4, device=device, dtype=torch.float64), x)


@requires_cuda
def test_more_items_than_one_launch_holds() -> None:
    # Items lie along the grid's y axis, which CUDA limits to 65535 blocks.
    x = _tokens((70_000, 3, 2), torch.device("cuda")).requires_grad_()
    out = kernelkit.pairwise_l1(x)
    grad = torch.randn_like(out)

    (ours,) = torch.autograd.grad(out, x, grad)

    torch.testing.assert_close(out, torch.cdist(x, x, p=1))
    torch.testing.assert_close(ours.double(), _reference_backward(grad, x.detach()), rtol=1e-5, atol=1e-5)
