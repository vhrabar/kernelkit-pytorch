#include "torch_binding.h"

#include "registration.h"

#include <torch/csrc/stable/library.h>

// Operator schemas. TORCH_EXTENSION_NAME carries the namespace: kernel-builder suffixes it with a per-build hash
STABLE_TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    ops.def("pairwise_l1(Tensor input) -> Tensor");
    ops.def("pairwise_l1_backward(Tensor grad_output, Tensor input) -> Tensor");
}

#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)

// Keep in step with csrc/gpu/bindings.cpp, which registers the same ops in the CMake build.
STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, ops) {
    ops.impl("pairwise_l1", TORCH_BOX(&kernelkit::pairwise_l1));
    ops.impl("pairwise_l1_backward", TORCH_BOX(&kernelkit::pairwise_l1_backward));
}

#else

STABLE_TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CPU, ops) {
    ops.impl("pairwise_l1", TORCH_BOX(&kernelkit::pairwise_l1_cpu));
    ops.impl("pairwise_l1_backward", TORCH_BOX(&kernelkit::pairwise_l1_backward_cpu));
}

#endif

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
