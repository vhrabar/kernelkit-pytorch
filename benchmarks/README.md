# Benchmarks

Benchmarks are `bench_*.py` files run by `pytest-benchmark`. The results are also printed as a markdown table.

```bash
uv run --no-sync pytest benchmarks/
```

## `pairwise_l1` against `torch.cdist(x, x, p=1)`

Median times in float32, with torch 2.15.0 on an RTX 5070 Ti and a Ryzen 9 9950X3D (16 threads). ROCm has not been
benchmarked.

| Device | Pass | `(B, N, M)` | `torch.cdist` (ms) | kernelkit (ms) | Speedup |
|--------|------|-------------|-------------------:|---------------:|--------:|
| CUDA | forward | 1, 196, 128 | 0.076 | 0.018 | 4.3x |
| CUDA | forward | 64, 64, 64 | 0.465 | 0.030 | 15.6x |
| CUDA | forward | 1024, 16, 32 | 0.455 | 0.025 | 18.4x |
| CUDA | forward | 1, 2048, 3 | 6.317 | 0.086 | 73.1x |
| CUDA | backward | 1, 196, 128 | 0.129 | 0.040 | 3.3x |
| CUDA | backward | 64, 64, 64 | 0.743 | 0.043 | 17.2x |
| CUDA | backward | 1024, 16, 32 | 0.530 | 0.039 | 13.4x |
| CUDA | backward | 1, 2048, 3 | 7.358 | 0.145 | 50.7x |
| CPU | forward | 1, 196, 128 | 0.068 | 0.036 | 1.9x |
| CPU | forward | 64, 64, 64 | 0.235 | 0.132 | 1.8x |
| CPU | forward | 1024, 16, 32 | 0.086 | 0.140 | 0.6x |
| CPU | forward | 1, 2048, 3 | 0.367 | 0.042 | 8.8x |
| CPU | backward | 1, 196, 128 | 0.830 | 0.039 | 21.1x |
| CPU | backward | 64, 64, 64 | 5.431 | 0.111 | 48.8x |
| CPU | backward | 1024, 16, 32 | 2.815 | 0.068 | 41.5x |
| CPU | backward | 1, 2048, 3 | 15.360 | 1.048 | 14.7x |
