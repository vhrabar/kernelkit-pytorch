"""
``kernelkit.pairwise_l1`` against ``torch.cdist(x, x, p=1)``, forward and backward.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

import kernelkit
from benchmarks.conftest import cuda_sync, requires_cuda

# (batch, tokens, token size)
SHAPES = [
    (1, 196, 128),
    (64, 64, 64),
    (1024, 16, 32),
    (1, 2048, 3),
]
IMPLS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "kernelkit": kernelkit.pairwise_l1,
    "cdist": lambda x: torch.cdist(x, x, p=1),
}

pytestmark = [
    pytest.mark.parametrize("impl", IMPLS),
    pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s))),
    pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)]),
]


def _run(benchmark: Any, device: str, fn: Callable[[], object]) -> None:
    def run() -> None:
        fn()
        if device == "cuda":
            cuda_sync()

    run()
    benchmark(run)


def test_forward(benchmark: Any, device: str, shape: tuple[int, int, int], impl: str) -> None:
    x = torch.randn(shape, device=device)
    _run(benchmark, device, lambda: IMPLS[impl](x))


def test_backward(benchmark: Any, device: str, shape: tuple[int, int, int], impl: str) -> None:
    x = torch.randn(shape, device=device, requires_grad=True)
    out = IMPLS[impl](x)
    grad = torch.randn_like(out)
    _run(benchmark, device, lambda: torch.autograd.grad(out, x, grad, retain_graph=True))
