#ifndef KERNELKIT_GPU_KERNEL_FILES_H
#define KERNELKIT_GPU_KERNEL_FILES_H

/**
 * Calls @c X(Enumerator, name) once per device kernel file.
 *
 * @c name is the file's path under csrc/gpu without the @c _kernels.cu suffix, with each @c / written as @c _, so
 * gpu/foo/forward_kernels.cu is listed as @c X(kFooForward, foo_forward). The same files must be listed, as paths, in
 * @c KERNELKIT_KERNEL_FILES in CMakeLists.txt, which is what compiles and embeds them.
 */
#define KERNELKIT_FOR_EACH_KERNEL_FILE(X) X(kPairwiseL1, distance_pairwise_l1)

namespace kernelkit {

/// The kernel files the GPU code is built from. Each is embedded in the library as its own image.
enum class KernelFile {
#define KERNELKIT_KERNEL_FILE_ENUMERATOR(Enumerator, name) Enumerator,
    KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_KERNEL_FILE_ENUMERATOR)
#undef KERNELKIT_KERNEL_FILE_ENUMERATOR
};

/// Name of @p file, for error messages.
constexpr const char* kernel_file_name(const KernelFile file) {
#define KERNELKIT_KERNEL_FILE_NAME(Enumerator, name)                                                                   \
    if (file == KernelFile::Enumerator) {                                                                              \
        return #name;                                                                                                  \
    }
    KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_KERNEL_FILE_NAME)
#undef KERNELKIT_KERNEL_FILE_NAME
    return "unknown";
}

} // namespace kernelkit

#endif // KERNELKIT_GPU_KERNEL_FILES_H
