"""
Smoke tests: the package imports, loads its compiled libraries and exposes the API it advertises.
"""

from __future__ import annotations

import torch

import kernelkit
from kernelkit import _cmake_ops


def test_import_package() -> None:
    assert kernelkit.__doc__
    assert kernelkit.__version__


def test_public_api_matches_all() -> None:
    for name in kernelkit.__all__:
        assert hasattr(kernelkit, name), f"kernelkit.__all__ advertises missing attribute {name!r}"


def test_all_is_sorted_and_unique() -> None:
    assert kernelkit.__all__ == sorted(kernelkit.__all__)
    assert len(kernelkit.__all__) == len(set(kernelkit.__all__))


def test_the_base_library_is_loaded() -> None:
    path = _cmake_ops._find_library("_C")
    assert path is not None
    assert path in torch.ops.loaded_libraries
