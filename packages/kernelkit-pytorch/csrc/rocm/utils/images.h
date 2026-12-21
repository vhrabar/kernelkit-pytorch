#ifndef KERNELKIT_ROCM_IMAGES_H
#define KERNELKIT_ROCM_IMAGES_H

#include <gpu/utils/backend.h>

#include <cstddef>
#include <span>

namespace kernelkit::rocm {

/// One kernel image embedded in the library: a clang offload bundle for @c hipModuleLoadData.
struct EmbeddedImage {
    const char* target;
    const unsigned char* begin;
    const unsigned char* end;

    const void* data() const {
        return begin;
    }
    size_t size() const {
        return static_cast<size_t>(end - begin);
    }
};

/**
 * Every image built for @p file:
 * one per architecture in KERNELKIT_ROCM_ARCHS,
 * one per family target in KERNELKIT_ROCM_GENERIC_ARCHS,
 * the portable one (SPIR-V).
 *
 */
std::span<const EmbeddedImage> embedded_images(KernelFile file);

} // namespace kernelkit::rocm

#endif // KERNELKIT_ROCM_IMAGES_H
