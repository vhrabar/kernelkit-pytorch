#include "ops.h"
#include "registration.h"

#include <torch/csrc/stable/library.h>

// GPU implementations for the CMake / PyPI build, compiled into _C_cuda and _C_rocm and loaded after _C, where the
// schemas live. Keep in step with the kernel-builder block of torch-ext/torch_binding.cpp.
STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
    ops.impl("pairwise_l1", TORCH_BOX(&kernelkit::pairwise_l1));
    ops.impl("pairwise_l1_backward", TORCH_BOX(&kernelkit::pairwise_l1_backward));
}
