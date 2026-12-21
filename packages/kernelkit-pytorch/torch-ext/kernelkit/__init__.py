"""
KernelKit: missing and faster kernels for PyTorch on CUDA, ROCm and CPU.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from . import _cmake_ops  # loads the compiled libraries
from .functional import pairwise_l1

try:
    __version__ = _version("kernelkit-pytorch")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "__version__",
    "pairwise_l1",
]
