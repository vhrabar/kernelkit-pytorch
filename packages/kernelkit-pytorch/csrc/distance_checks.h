#ifndef KERNELKIT_DISTANCE_CHECKS_H
#define KERNELKIT_DISTANCE_CHECKS_H

#include <compat/check.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

/**
 * Argument checks the CPU and GPU pairwise distance operators share.
 */

namespace kernelkit {

inline void check_pairwise_l1_input(const torch::stable::Tensor& input) {
    using torch::headeronly::ScalarType;
    KERNELKIT_CHECK(input.dim() == 3, "kernelkit::pairwise_l1: input must be 3-D (B, N, M), got ", input.dim(), "-D");
    KERNELKIT_CHECK(input.scalar_type() == ScalarType::Float || input.scalar_type() == ScalarType::Double,
                    "kernelkit::pairwise_l1: input must be float32 or float64");
}

inline void check_pairwise_l1_backward_inputs(const torch::stable::Tensor& grad_output,
                                              const torch::stable::Tensor& input) {
    check_pairwise_l1_input(input);
    KERNELKIT_CHECK(grad_output.scalar_type() == input.scalar_type(),
                    "kernelkit::pairwise_l1_backward: grad_output and input must share a dtype");
    KERNELKIT_CHECK(grad_output.dim() == 3 && grad_output.size(0) == input.size(0) &&
                        grad_output.size(1) == input.size(1) && grad_output.size(2) == input.size(1),
                    "kernelkit::pairwise_l1_backward: grad_output must be (B, N, N) for an input of (B, N, M)");
}

} // namespace kernelkit

#endif // KERNELKIT_DISTANCE_CHECKS_H
