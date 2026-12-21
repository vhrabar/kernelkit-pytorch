#include <cuda/utils/driver.h>
#include <gpu/utils/backend.h>

#include <cuda.h>

#include <compat/check.h>
#include <kernel_fatbins.h>

namespace kernelkit {

namespace {

/**
 * Loads a fatbin embedded in the library. The result is context-independent: each device loads its own copy of the
 * code the first time a kernel from it is launched there.
 *
 * @param image  Start of the fatbin, aligned to 8 bytes.
 * @param what   Name used in the error message.
 */
[[maybe_unused]] Library load_fatbin(const void* image, const char* what) {
    const Driver& cu = driver();
    CUlibrary library = nullptr;
    const CUresult result = cu.cuLibraryLoadData(&library, image, nullptr, nullptr, 0, nullptr, nullptr, 0);
    if (result == CUDA_ERROR_NO_BINARY_FOR_GPU || result == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
        KERNELKIT_CHECK(false, "kernelkit: the ", what, " kernels were built with CUDA ", CUDA_VERSION / 1000, ".",
                        (CUDA_VERSION % 1000) / 10, " and the driver (CUDA ", cu.version / 1000, ".",
                        (cu.version % 1000) / 10, ") cannot run them on this GPU. Update the NVIDIA driver.");
    }
    check_cu(result, "loading the kernels (cuLibraryLoadData)");
    return library;
}

} // namespace

Library kernel_library(const KernelFile file) {
#define KERNELKIT_LOAD_FATBIN(Enumerator, name)                                                                        \
    if (file == KernelFile::Enumerator) {                                                                              \
        static const Library library = load_fatbin(kernelkit_##name##_fatbin, #name);                                  \
        return library;                                                                                                \
    }
    KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_LOAD_FATBIN)
#undef KERNELKIT_LOAD_FATBIN
    KERNELKIT_CHECK(false, "kernelkit: unknown kernel file ", static_cast<int>(file));
    return nullptr;
}

KernelHandle find_kernel(const Library library, const char* name) {
    CUkernel kernel = nullptr;
    check_cu(driver().cuLibraryGetKernel(&kernel, static_cast<CUlibrary>(library), name), name);
    return kernel;
}

} // namespace kernelkit
