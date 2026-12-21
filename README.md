# KernelKit

[![PyPI version](https://img.shields.io/pypi/v/kernelkit-pytorch?logo=pypi&logoColor=white&style=for-the-badge)](https://pypi.org/project/kernelkit-pytorch/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](packages/kernelkit-pytorch/pyproject.toml)
[![PyTorch 2.13+](https://img.shields.io/badge/pytorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge)](https://pytorch.org/)
[![CUDA 12 | 13](https://img.shields.io/badge/CUDA-12%20%7C%2013-76B900?logo=nvidia&logoColor=white&style=for-the-badge)](#supported-hardware)
[![ROCm 10](https://img.shields.io/badge/ROCm-10-ED1C24?logo=amd&logoColor=white&style=for-the-badge)](#supported-hardware)
[![License: MIT AND BSD-3-Clause](https://img.shields.io/badge/license-MIT%20AND%20BSD--3--Clause-blue?style=for-the-badge)](#license)

Kernels that PyTorch lacks, and faster versions of ones it has, on CUDA, ROCm and CPU.

| Operator | What it computes |
|----------|------------------|
| `kernelkit.pairwise_l1(x)` | `torch.cdist(x, x, p=1)`: L1 distances between the tokens of each item, `(B, N, M)` to `(B, N, N)`, differentiable |

[benchmarks/README.md](benchmarks/README.md) compares them with PyTorch.

## Supported hardware

### Platforms

| OS | CPU architecture | CPU kernels | CUDA kernels | ROCm kernels |
|----|------------------|:-----------:|:------------:|:------------:|
| Linux | x86_64 | yes | yes | yes |
| Linux | aarch64 | yes | yes | no |
| Windows | x86_64 | yes | yes | no |
| Windows | ARM64 | yes | yes | no |
| macOS 14+ | ARM64 (Apple Silicon) | yes | no | no |

There is no MPS (Apple GPU) backend.

### GPU targets

These are the default build targets. The GPUs named are examples.

| Backend | Kernel image | Targets |
|---------|--------------|---------|
| CUDA | native | **7.5** Turing (RTX 20, GTX 16, T4), **8.0** Ampere (A100), **8.6** Ampere (RTX 30, A10, A40), **8.9** Ada (RTX 40, L4, L40), **9.0** Hopper (H100, H200), **10.0** Blackwell (B200), **12.0** Blackwell (RTX 50) |
| CUDA | PTX, compiled by the driver | later GPUs, above **12.0** |
| ROCm | native | **gfx90a** CDNA 2 (MI210, MI250, MI250X), **gfx942** CDNA 3 (MI300A, MI300X, MI325X), **gfx950** CDNA 4 (MI350X, MI355X), **gfx1100** RDNA 3 (RX 7900, PRO W7800, PRO W7900), **gfx1201** RDNA 4 (RX 9070, AI PRO R9700) |
| ROCm | generic, one per family | **gfx1030-gfx1036** RDNA 2 (PRO W6800, Ryzen 7000 and 9000 desktop iGPUs) with `gfx10-3-generic`; **gfx1101-gfx1103**, **gfx1150-gfx1154** RDNA 3 and 3.5 (RX 7800 XT, RX 7600, Ryzen AI 300) with `gfx11-generic`; **gfx1200** RDNA 4 (RX 9060) with `gfx12-generic` |
| ROCm | portable SPIR-V, compiled by the HIP runtime | any other |

Windows ARM64 builds carry only CUDA 8.9, 10.0 and 12.0, plus the PTX.

### Minimum driver versions

| Backend | Build | Linux | Windows |
|---------|-------|-------|---------|
| CUDA | CUDA 12.x toolkit | 525.60.13 | 528.33 |
| CUDA | CUDA 13.x toolkit | 580 | 580 |
| CUDA | Windows ARM64 (13.4) | - | 616.41 |
| ROCm | ROCm 10.0 |  30.10.0 | - |


## How it uses the CUDA and HIP stack

Both backends compile the same kernel sources in `csrc/gpu`: `nvcc` builds them for CUDA and `hipcc` for ROCm. The result
is up to three libraries, and none of them links a CUDA or HIP runtime:

| Library | Loaded when | GPU API, opened at run time |
|---------|-------------|-----------------------------|
| `_C` | always; holds the op schemas and the CPU kernels | none |
| `_C_cuda` | torch is a CUDA build | NVIDIA driver: `libcuda.so.1`, or `nvcuda.dll` on Windows |
| `_C_rocm` | torch is a ROCm 10 or newer build | HIP runtime: the `libamdhip64` torch has already loaded |


All calls into torch go through its stable C++ ABI, which is why one build works with torch 2.13 and later, and with both
CUDA 12 and CUDA 13 torch. A CPU-only torch loads `_C` alone. [docs/install.md](docs/install.md) covers the ROCm environment
variables and a known `gfx1036` driver bug.

## Layout

This is an [uv](https://docs.astral.sh/uv/) workspace:

- `packages/kernelkit-pytorch` - the published package.
  - `csrc/cuda`, `csrc/rocm` - the CUDA driver and HIP runtime, resolved at run time rather than linked.
  - `csrc/gpu` - host and device code both GPU backends share.
  - `csrc/compat` - stand-ins for torch internals the stable ABI does not expose.
  - `torch-ext` - the op schemas and the Python package.
- `tests`, `benchmarks`, `docs`, `scripts`.

## Building from source

`torch` comes from one dependency group per backend, and one has to be chosen explicitly:

```bash
uv sync --no-default-groups --group dev --group cu132-newest   # or cpu-newest, rocm-gfx1100, ...
uv run --no-sync pytest tests/
```

The CUDA library is built when `nvcc` is found and the ROCm one when `hipcc` is; `-DKERNELKIT_CUDA=OFF` and
`-DKERNELKIT_ROCM=OFF` in `CMAKE_ARGS` turn them off. [docs/building.md](docs/building.md) has the rest.

## License

Released under the MIT License. See [`LICENSE`](LICENSE). Parts are derived from PyTorch under BSD-3-Clause; see
[`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).

Copyright © 2026 Vedran Hrabar
