#ifndef KERNELKIT_COMPAT_GRAIN_SIZE_H
#define KERNELKIT_COMPAT_GRAIN_SIZE_H

#include <cstdint>

namespace kernelkit {

/**
 * Smallest number of iterations worth handing to a single thread in a parallel_for.
 *
 * Stands in for @c at::internal::GRAIN_SIZE, which lives in ATen/TensorIterator.h. The value is the one torch
 * uses, so the work split is unchanged.
 */
constexpr int64_t kGrainSize = 32768;

} // namespace kernelkit

#endif // KERNELKIT_COMPAT_GRAIN_SIZE_H
