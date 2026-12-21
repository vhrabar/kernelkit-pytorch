"""
Stateless operators backed by the compiled CUDA, ROCm and CPU kernels.
"""

from __future__ import annotations

from typing import override

import torch
from torch.autograd.function import FunctionCtx, once_differentiable

from ._cmake_ops import ops


class _PairwiseL1Function(torch.autograd.Function):
    """Autograd binding for ``pairwise_l1`` / ``pairwise_l1_backward``."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, input_: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        ctx.save_for_backward(input_)
        result: torch.Tensor = ops.pairwise_l1(input_)
        return result

    @staticmethod
    @override
    @once_differentiable
    def backward(ctx: FunctionCtx, grad_output: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore[bad-override]
        (input_,) = ctx.saved_tensors  # type: ignore[attr-defined]
        result: torch.Tensor = ops.pairwise_l1_backward(grad_output, input_)
        return result


def pairwise_l1(input_: torch.Tensor) -> torch.Tensor:
    """
    L1 distance between every two tokens of each item, as ``torch.cdist(input_, input_, p=1)`` computes it.

    Differentiable once. Coordinates that are equal in both tokens contribute no gradient.

    :param input_: tokens of shape ``(B, N, M)``, floating dtype, on a CUDA, ROCm or CPU device. ``float16`` and
        ``bfloat16`` are converted to ``float32`` first, also under autocast. Each distance is a plain running sum, so
        for tokens of around 1000 values ``float32`` rounds somewhat more than ``cdist`` does (about 1e-6 relative).
    :return: distances of shape ``(B, N, N)``, ``float64`` for a ``float64`` input and ``float32`` otherwise.
    """
    if input_.dtype in (torch.float16, torch.bfloat16):
        input_ = input_.float()
    result: torch.Tensor = _PairwiseL1Function.apply(input_)
    return result
