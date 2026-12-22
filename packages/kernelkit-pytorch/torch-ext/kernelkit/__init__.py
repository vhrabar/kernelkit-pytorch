"""
KernelKit: missing and faster kernels for PyTorch on CUDA, ROCm and CPU.
"""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from . import _cmake_ops  # loads the compiled libraries
from .functional import pairwise_l1

try:
    __version__ = _version("kernelkit-pytorch")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"


def get_include() -> str:
    """
    Directory to add to a C++ or CUDA build's include path. No header needs a library to link.

    ``kernelkit/ops.h`` calls the operators through the torch dispatcher; ``import kernelkit`` has to run before the
    first call. ``kernelkit/cuda/l1_tile.cuh`` is CUDA device code to inline into other kernels, which then do not need
    KernelKit at run time.
    """
    # An editable install keeps the installed files in a second directory of the package path
    for pkg_dir in __path__:
        include = os.path.join(pkg_dir, "include")
        if os.path.isfile(os.path.join(include, "kernelkit", "ops.h")):
            return include
    raise FileNotFoundError(f"The KernelKit C++ headers were not found in {list(__path__)}. Reinstall the package.")


__all__ = [
    "__version__",
    "get_include",
    "pairwise_l1",
]
