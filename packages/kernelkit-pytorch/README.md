# KernelKit

[![PyPI version](https://img.shields.io/pypi/v/kernelkit-pytorch?logo=pypi&logoColor=white&style=for-the-badge)](https://pypi.org/project/kernelkit-pytorch/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://github.com/vhrabar/kernelkit-pytorch/blob/main/packages/kernelkit-pytorch/pyproject.toml)
[![PyTorch 2.13+](https://img.shields.io/badge/pytorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge)](https://pytorch.org/)
[![CUDA 12 | 13](https://img.shields.io/badge/CUDA-12%20%7C%2013-76B900?logo=nvidia&logoColor=white&style=for-the-badge)](https://github.com/vhrabar/kernelkit-pytorch#supported-hardware)
[![ROCm 10](https://img.shields.io/badge/ROCm-10-ED1C24?logo=amd&logoColor=white&style=for-the-badge)](https://github.com/vhrabar/kernelkit-pytorch#supported-hardware)
[![License: MIT AND BSD-3-Clause](https://img.shields.io/badge/license-MIT%20AND%20BSD--3--Clause-blue?style=for-the-badge)](#license)

Kernels that PyTorch lacks, and faster versions of ones it has, on CUDA, ROCm and CPU.

```bash
pip install kernelkit-pytorch
```

The import name is `kernelkit`.

```python
import kernelkit

d = kernelkit.pairwise_l1(x)  # torch.cdist(x, x, p=1) for x of shape (B, N, M), with its backward
```

The kernels are built against PyTorch's stable C++ ABI, so one wheel loads on torch 2.13 and every later release, next to a CUDA 12, CUDA 13, ROCm 10 or CPU-only torch.

## Requirements

Python 3.12 or newer and torch 2.13 or newer. The wheels cover:

| Platform | Kernels | Minimum GPU driver |
|----------|---------|--------------------|
| Linux x86_64 | CPU, CUDA, ROCm | NVIDIA 525.60.13; `amdgpu` 30.10.0 for ROCm 10.0 |
| Linux aarch64 | CPU, CUDA | NVIDIA 525.60.13 |
| Windows x86_64 | CPU, CUDA | NVIDIA 528.33 |
| Windows ARM64 | CPU, CUDA | NVIDIA 616.41 |
| macOS 14+ (Apple Silicon) | CPU | - |

A newer GPU needs the first driver that supports it.

- **CUDA:** compute capability 7.5 (Turing) and up; 8.9, 10.0 and 12.0 and up on Windows ARM64.
- **ROCm:** `gfx90a`, `gfx942`, `gfx950` and RDNA 2 to 4, with a portable SPIR-V image for other GPUs.

The [full list of GPU targets and drivers](https://github.com/vhrabar/kernelkit-pytorch#supported-hardware) is on GitHub.

## License

MIT, with parts derived from PyTorch under BSD-3-Clause (see `THIRD_PARTY_NOTICES`).

Copyright © 2026 Vedran Hrabar.
