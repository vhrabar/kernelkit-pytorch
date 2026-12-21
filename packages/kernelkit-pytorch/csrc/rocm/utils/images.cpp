// The tables of embedded kernel images, which kernel_images.S builds.

#include <rocm/utils/images.h>

#include <cstddef>
#include <type_traits>

// kernel_images.S writes each row as three 8-byte addresses.
static_assert(std::is_standard_layout_v<kernelkit::rocm::EmbeddedImage>);
static_assert(sizeof(kernelkit::rocm::EmbeddedImage) == 24 && alignof(kernelkit::rocm::EmbeddedImage) == 8);
static_assert(offsetof(kernelkit::rocm::EmbeddedImage, target) == 0);
static_assert(offsetof(kernelkit::rocm::EmbeddedImage, begin) == 8);
static_assert(offsetof(kernelkit::rocm::EmbeddedImage, end) == 16);

#define KERNELKIT_DECLARE_IMAGES(Enumerator, name)                                                                     \
    extern "C" [[gnu::visibility("hidden")]] const kernelkit::rocm::EmbeddedImage kernelkit_##name##_images[];         \
    extern "C" [[gnu::visibility("hidden")]] const std::size_t kernelkit_##name##_image_count;
KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_DECLARE_IMAGES)
#undef KERNELKIT_DECLARE_IMAGES

namespace kernelkit::rocm {

std::span<const EmbeddedImage> embedded_images([[maybe_unused]] const KernelFile file) {
#define KERNELKIT_IMAGES_OF(Enumerator, name)                                                                          \
    if (file == KernelFile::Enumerator) {                                                                              \
        return {kernelkit_##name##_images, kernelkit_##name##_image_count};                                            \
    }
    KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_IMAGES_OF)
#undef KERNELKIT_IMAGES_OF
    return {};
}

} // namespace kernelkit::rocm
