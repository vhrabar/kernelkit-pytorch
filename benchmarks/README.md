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
| CUDA | forward | 1, 196, 128 | 0.076 | 0.030 | 2.5x |
| CUDA | forward | 64, 64, 64 | 0.465 | 0.063 | 7.4x |
| CUDA | forward | 1024, 16, 32 | 0.455 | 0.025 | 18.2x |
| CUDA | forward | 1, 2048, 3 | 6.317 | 0.084 | 75.2x |
| CUDA | backward | 1, 196, 128 | 0.131 | 0.039 | 3.4x |
| CUDA | backward | 64, 64, 64 | 0.745 | 0.046 | 16.2x |
| CUDA | backward | 1024, 16, 32 | 0.533 | 0.036 | 14.8x |
| CUDA | backward | 1, 2048, 3 | 7.359 | 0.148 | 49.7x |
| CPU | forward | 1, 196, 128 | 0.079 | 0.042 | 1.9x |
| CPU | forward | 64, 64, 64 | 0.240 | 0.142 | 1.7x |
| CPU | forward | 1024, 16, 32 | 0.109 | 0.160 | 0.7x |
| CPU | forward | 1, 2048, 3 | 0.625 | 0.075 | 8.3x |
| CPU | backward | 1, 196, 128 | 0.844 | 0.049 | 17.2x |
| CPU | backward | 64, 64, 64 | 5.556 | 0.148 | 37.5x |
| CPU | backward | 1024, 16, 32 | 2.918 | 0.095 | 30.7x |
| CPU | backward | 1, 2048, 3 | 16.715 | 1.139 | 14.7x |
