# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.2] - 2026-12-22

### Added

- The wheel ships a C++ header, `kernelkit/ops.h`, to call the operators from other C++ and CUDA extensions; `kernelkit.get_include()` returns its include directory.

## [0.0.1] - 2026-12-21

### Added

- `kernelkit.pairwise_l1`: pairwise L1 distances within each item, `torch.cdist(x, x, p=1)`, with its backward, on CUDA, ROCm and CPU.

[Unreleased]: https://github.com/vhrabar/kernelkit-pytorch/compare/v0.0.2...HEAD
[0.0.2]: https://github.com/vhrabar/kernelkit-pytorch/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/vhrabar/kernelkit-pytorch/releases/tag/v0.0.1
