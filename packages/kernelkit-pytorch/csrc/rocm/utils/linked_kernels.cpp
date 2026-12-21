// The ROCm side of the kernel-builder build, whose kernels are compiled into the extension.
//
// The HIP runtime registers the code objects at load time and picks the one for each GPU itself, so a kernel is
// launched through its host-side handle and needs no per-device lookup.

#include <gpu/utils/backend.h>
#include <gpu/utils/linked_kernels.h>
#include <rocm/utils/runtime.hip.h>

namespace kernelkit {

KernelHandle find_kernel(const Library library, const char* name) {
    return const_cast<void*>(linked_kernel(library, name));
}

void launch_kernel_raw(const KernelHandle kernel, const Dim3 grid, const Dim3 block, const size_t smem,
                       const Stream stream, void** args) {
    rocm::check_hip(rocm::runtime().hipLaunchKernel(kernel, dim3(grid.x, grid.y, grid.z),
                                                    dim3(block.x, block.y, block.z), args, smem,
                                                    static_cast<hipStream_t>(stream)),
                    "HIP kernel launch");
}

} // namespace kernelkit
