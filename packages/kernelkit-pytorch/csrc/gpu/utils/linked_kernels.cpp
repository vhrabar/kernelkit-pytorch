// The kernel table of builds that compile the kernels into the extension (kernel-builder).

#include <gpu/entry_points.h>
#include <gpu/utils/backend.h>
#include <gpu/utils/linked_kernels.h>

#include <compat/check.h>

#include <cstring>
#include <vector>

namespace kernelkit {

#define KERNELKIT_DECLARE_ENTRY_POINT(File, name, Fn) extern "C" Fn name;
KERNELKIT_FOR_EACH_ENTRY_POINT(KERNELKIT_DECLARE_ENTRY_POINT)
#undef KERNELKIT_DECLARE_ENTRY_POINT

namespace {

struct EntryPoint {
    KernelFile file;
    const char* name;
    const void* handle;
};

/// Every entry point of every kernel file.
const std::vector<EntryPoint>& entry_points() {
#define KERNELKIT_ENTRY_POINT_ROW(File, name, Fn) {KernelFile::File, #name, reinterpret_cast<const void*>(&name)},
    static const std::vector<EntryPoint> table = {KERNELKIT_FOR_EACH_ENTRY_POINT(KERNELKIT_ENTRY_POINT_ROW)};
#undef KERNELKIT_ENTRY_POINT_ROW
    return table;
}

} // namespace

Library kernel_library(const KernelFile file) {
    // The kernels are already in the process, so a library is only the file it stands for.
#define KERNELKIT_LINKED_LIBRARY(Enumerator, name)                                                                     \
    if (file == KernelFile::Enumerator) {                                                                              \
        static KernelFile library = KernelFile::Enumerator;                                                            \
        return &library;                                                                                               \
    }
    KERNELKIT_FOR_EACH_KERNEL_FILE(KERNELKIT_LINKED_LIBRARY)
#undef KERNELKIT_LINKED_LIBRARY
    KERNELKIT_CHECK(false, "kernelkit: unknown kernel file ", static_cast<int>(file));
    return nullptr;
}

const void* linked_kernel(const Library library, const char* name) {
    const KernelFile file = *static_cast<const KernelFile*>(library);
    for (const EntryPoint& entry : entry_points()) {
        if (entry.file == file && std::strcmp(entry.name, name) == 0) {
            return entry.handle;
        }
    }
    KERNELKIT_CHECK(false, "kernelkit: no kernel named ", name);
    return nullptr;
}

} // namespace kernelkit
