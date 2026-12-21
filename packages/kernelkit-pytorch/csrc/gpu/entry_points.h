#ifndef KERNELKIT_GPU_ENTRY_POINTS_H
#define KERNELKIT_GPU_ENTRY_POINTS_H

#include <gpu/distance/entry_points.h>

/**
 * Named kernel entry points, shared by the device code that defines them and the host code that launches them.
 *
 * Every kernel is reached through an @c extern "C" @c __global__ wrapper, so it can be looked up by a fixed symbol name
 * instead of by template instantiation. Plain C++: included by the host .cpp files as well as the device .cu files.
 */

/**
 * Calls @c X(File, name, Fn) once per entry point: the @ref kernelkit::KernelFile enumerator of the file that defines
 * it, its symbol name, and its function type (an alias, so that it holds no comma).
 *
 * Only kernel-builder builds read this list, since they link the kernels in and need a table to find them by name.
 */
#define KERNELKIT_FOR_EACH_ENTRY_POINT(X)                                                                              \
    KERNELKIT_PAIRWISE_L1_ENTRY_POINTS(X, float, f32)                                                                  \
    KERNELKIT_PAIRWISE_L1_ENTRY_POINTS(X, double, f64)

#endif // KERNELKIT_GPU_ENTRY_POINTS_H
