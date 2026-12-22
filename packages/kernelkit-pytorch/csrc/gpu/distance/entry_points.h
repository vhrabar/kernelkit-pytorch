#ifndef KERNELKIT_GPU_DISTANCE_ENTRY_POINTS_H
#define KERNELKIT_GPU_DISTANCE_ENTRY_POINTS_H

#include <cstdint>

/**
 * Entry points of gpu/distance/pairwise_l1_kernels.cu. Plain C++: host and device code both include it.
 */

/// Calls @c X(scalar_t, suffix) once per dtype the kernels are built for.
#define KERNELKIT_PAIRWISE_L1_FOR_EACH_DTYPE(X)                                                                        \
    X(float, f32)                                                                                                      \
    X(double, f64)

namespace kernelkit {

/// Threads per block of every pairwise L1 kernel.
constexpr int kPairwiseL1Threads = 256;

/// p, d, N, M, then the first block's z and y index.
template <typename scalar_t>
using PairwiseL1ForwardFn = void(const scalar_t*, scalar_t*, int64_t, int64_t, unsigned int, unsigned int);

/// p, g, o, N, M, then the first block's z and y index.
template <typename scalar_t>
using PairwiseL1BackwardFn = void(const scalar_t*, const scalar_t*, scalar_t*, int64_t, int64_t, unsigned int,
                                  unsigned int);

} // namespace kernelkit

/// The rows of @ref KERNELKIT_FOR_EACH_ENTRY_POINT for one dtype.
#define KERNELKIT_PAIRWISE_L1_ENTRY_POINTS(X, scalar_t, suffix)                                                        \
    X(kPairwiseL1, kernelkit_pairwise_l1_shared_##suffix, PairwiseL1ForwardFn<scalar_t>)                               \
    X(kPairwiseL1, kernelkit_pairwise_l1_global_##suffix, PairwiseL1ForwardFn<scalar_t>)                               \
    X(kPairwiseL1, kernelkit_pairwise_l1_backward_shared_##suffix, PairwiseL1BackwardFn<scalar_t>)                     \
    X(kPairwiseL1, kernelkit_pairwise_l1_backward_global_##suffix, PairwiseL1BackwardFn<scalar_t>)

/**
 * The float32 forward kernels that compute 32 distances per warp.
 */
#define KERNELKIT_PAIRWISE_L1_ROWS_ENTRY_POINTS(X)                                                                     \
    X(kPairwiseL1, kernelkit_pairwise_l1_rows_shared_f32, PairwiseL1ForwardFn<float>)                                  \
    X(kPairwiseL1, kernelkit_pairwise_l1_rows_global_f32, PairwiseL1ForwardFn<float>)

#endif // KERNELKIT_GPU_DISTANCE_ENTRY_POINTS_H
