#ifndef KERNELKIT_PUBLIC_OPS_H
#define KERNELKIT_PUBLIC_OPS_H

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/util/Exception.h>

#include <array>

/**
 * The KernelKit operators for other C++ and CUDA code; shipped in the wheel, see kernelkit.get_include().
 *
 * Header-only: each function calls its operator through the torch dispatcher, which picks the CPU, CUDA or ROCm kernel
 * from the tensor's device, so there is no KernelKit library to link. The operators have to be registered before the
 * first call, which `import kernelkit` does. Calls are not recorded by autograd; use the backward functions.
 *
 * Needs torch 2.13 or newer.
 */

namespace kernelkit::ops {

/**
 * Pairwise L1 distances between the tokens of each item: out[b,i,j] = sum_c |input[b,i,c] - input[b,j,c]|.
 *
 * @param input  Tensor of shape (B, N, M), float32 or float64.
 * @return       Distances of shape (B, N, N), same dtype and device as @p input.
 */
inline torch::stable::Tensor pairwise_l1(const torch::stable::Tensor& input) {
    std::array<StableIValue, 1> stack{torch::stable::detail::from(input)};
    STABLE_TORCH_ERROR_CODE_CHECK(torch_call_dispatcher("kernelkit::pairwise_l1", "", stack.data(), TORCH_ABI_VERSION));
    return torch::stable::detail::to<torch::stable::Tensor>(stack[0]);
}

/**
 * Backward pass of @ref pairwise_l1. A pair of equal coordinates contributes no gradient.
 *
 * @param grad_output  Gradient of the distances, shape (B, N, N), same dtype and device as @p input.
 * @param input        The forward input, shape (B, N, M).
 * @return             Gradient of @p input, same shape and dtype.
 */
inline torch::stable::Tensor pairwise_l1_backward(const torch::stable::Tensor& grad_output,
                                                  const torch::stable::Tensor& input) {
    std::array<StableIValue, 2> stack{torch::stable::detail::from(grad_output), torch::stable::detail::from(input)};
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_call_dispatcher("kernelkit::pairwise_l1_backward", "", stack.data(), TORCH_ABI_VERSION));
    return torch::stable::detail::to<torch::stable::Tensor>(stack[0]);
}

} // namespace kernelkit::ops

#endif // KERNELKIT_PUBLIC_OPS_H
