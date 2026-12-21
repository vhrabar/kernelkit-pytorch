#ifndef KERNELKIT_GPU_DECLARATIONS_H
#define KERNELKIT_GPU_DECLARATIONS_H

/**
 * Lanes per logical warp. This is the unit kernels work in, not the hardware width: an AMD wave can be 64 lanes, which
 * the kernels treat as two logical warps (see gpu/utils/shuffle.cuh).
 */
constexpr int WARP_SIZE = 32;

#endif // KERNELKIT_GPU_DECLARATIONS_H
