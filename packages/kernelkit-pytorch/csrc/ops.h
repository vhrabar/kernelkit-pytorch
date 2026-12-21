#ifndef KERNELKIT_OPS_H
#define KERNELKIT_OPS_H

#include <torch/csrc/stable/tensor.h>

/**
 * Declarations of every operator, CPU and GPU, for the bindings to register.
 */

namespace kernelkit {

/// The operators work on stable-ABI tensors
using torch::stable::Tensor;

/**
 * Pairwise L1 distances between the tokens of each item: out[b,i,j] = sum_c |input[b,i,c] - input[b,j,c]|.
 *
 * @param input  GPU tensor of shape (B, N, M), float32 or float64.
 * @return       Distances of shape (B, N, N), same dtype as @p input.
 */
Tensor pairwise_l1(const Tensor& input);

/**
 * Backward pass of @ref pairwise_l1. A pair of equal coordinates contributes no gradient.
 *
 * @param grad_output  Gradient of the distances, shape (B, N, N), same dtype as @p input. It need not be symmetric.
 * @param input        The forward input, shape (B, N, M).
 * @return             Gradient of @p input, same shape and dtype.
 */
Tensor pairwise_l1_backward(const Tensor& grad_output, const Tensor& input);

/// @ref pairwise_l1 for CPU tensors.
Tensor pairwise_l1_cpu(const Tensor& input);

/// @ref pairwise_l1_backward for CPU tensors.
Tensor pairwise_l1_backward_cpu(const Tensor& grad_output, const Tensor& input);

} // namespace kernelkit

#endif // KERNELKIT_OPS_H
