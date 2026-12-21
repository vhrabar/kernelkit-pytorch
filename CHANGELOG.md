# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `kernelkit.pairwise_l1`: pairwise L1 distances within each item, `torch.cdist(x, x, p=1)`, with its backward, on CUDA, ROCm and CPU.

[Unreleased]: https://github.com/vhrabar/kernelkit-pytorch
