"""
Shared fixtures and constants for the test suite
"""

from __future__ import annotations

import pytest
import torch

from kernelkit import _cmake_ops


def _has_kernels(dispatch_key: str) -> bool:
    return any(
        torch._C._dispatch_has_kernel_for_dispatch_key(_cmake_ops.add_op_namespace_prefix(op), dispatch_key)
        for op in _cmake_ops._OPS
    )


# Each kernel-builder variant registers implementations for its own backend only: the CPU variant has no CUDA ones
# and the CUDA variant has no CPU ones. The CMake build registers both.
CPU_KERNELS = _has_kernels("CPU")

CUDA_AVAILABLE = torch.cuda.is_available() and _has_kernels("CUDA")
DEVICES = ["cpu"] + (["cuda"] if CUDA_AVAILABLE else [])

requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires a CUDA device")

requires_cpu_kernels = pytest.mark.skipif(not CPU_KERNELS, reason="this build has no CPU kernels")


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    """Every available device (``cpu`` plus ``cuda`` when present)."""
    if request.param == "cpu" and not CPU_KERNELS:
        pytest.skip("this build has no CPU kernels")
    return torch.device(request.param)
