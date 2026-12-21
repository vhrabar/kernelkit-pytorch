---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}tags:
- kernels
---

# KernelKit

Kernels that PyTorch lacks, and faster versions of ones it has, on CUDA, ROCm and CPU.

This repository holds the builds for the [`kernels` library](https://github.com/huggingface/kernels). The source is at [github.com/vhrabar/kernelkit-pytorch](https://github.com/vhrabar/kernelkit-pytorch).

## How to use

```python
# make sure `kernels` is installed: `pip install -U kernels`
from kernels import get_kernel

kernelkit = get_kernel("{{ repo_id }}", version={{version}})
```

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% else %}

Function list not available.
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}

## Benchmarks
{% if has_benchmark %}

Benchmarking script is available for this kernel. Run `kernels benchmark {{ repo_id }} --version {{ version }}`.
{% else %}

No benchmark available yet.
{% endif %}
{% if upstream %}

## Upstream

The original source code for this kernel comes from {{ upstream }}.
{% endif %}
{% if source %}

## Source

The kernel-builder formatted source for this kernel is available at {{ source }}.
{% endif %}

## License

MIT. Parts of the CUDA backend are derived from PyTorch (BSD-3-Clause); every build ships `LICENSE.txt` and `THIRD_PARTY_NOTICES.txt` next to its library.
