#include "ops.h"

#include <gpu/distance/entry_points.h>
#include <gpu/utils/backend.h>
#include <gpu/utils/launch.h>
#include <gpu/utils/smem.h>

#include <compat/check.h>
#include <distance_checks.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cstddef>
#include <cstdint>

namespace kernelkit {

namespace {

/// The entry points for one dtype, looked up by name on first use; specialised per dtype below.
template <typename scalar_t>
struct PairwiseL1Kernels {
    Kernel<PairwiseL1ForwardFn<scalar_t>> forward_shared;
    Kernel<PairwiseL1ForwardFn<scalar_t>> forward_global;
    Kernel<PairwiseL1BackwardFn<scalar_t>> backward_shared;
    Kernel<PairwiseL1BackwardFn<scalar_t>> backward_global;
};

template <typename scalar_t>
const PairwiseL1Kernels<scalar_t>& pairwise_l1_kernels();

// The members are initialised in the order KERNELKIT_PAIRWISE_L1_ENTRY_POINTS lists the kernels.
#define KERNELKIT_PAIRWISE_L1_GET(File, name, ...) get_kernel<__VA_ARGS__>(library, #name),
#define KERNELKIT_PAIRWISE_L1_TABLE(scalar_t, suffix)                                                                  \
    template <>                                                                                                        \
    const PairwiseL1Kernels<scalar_t>& pairwise_l1_kernels<scalar_t>() {                                               \
        static const PairwiseL1Kernels<scalar_t> kernels = [] {                                                        \
            const Library library = kernel_library(KernelFile::kPairwiseL1);                                           \
            return PairwiseL1Kernels<scalar_t>{                                                                        \
                KERNELKIT_PAIRWISE_L1_ENTRY_POINTS(KERNELKIT_PAIRWISE_L1_GET, scalar_t, suffix)};                      \
        }();                                                                                                           \
        return kernels;                                                                                                \
    }
KERNELKIT_PAIRWISE_L1_FOR_EACH_DTYPE(KERNELKIT_PAIRWISE_L1_TABLE)

#if defined(KERNELKIT_CUDA_BACKEND)
/// The float32 forward kernels that compute 32 distances per warp, in the order the entry points list them.
struct PairwiseL1RowsKernels {
    Kernel<PairwiseL1ForwardFn<float>> shared;
    Kernel<PairwiseL1ForwardFn<float>> global;
};

const PairwiseL1RowsKernels& pairwise_l1_rows_kernels() {
    static const PairwiseL1RowsKernels kernels = [] {
        const Library library = kernel_library(KernelFile::kPairwiseL1);
        return PairwiseL1RowsKernels{KERNELKIT_PAIRWISE_L1_ROWS_ENTRY_POINTS(KERNELKIT_PAIRWISE_L1_GET)};
    }();
    return kernels;
}

/// Whether those are the faster ones: only for a multiple of 32 values per token, and not for tiny items.
constexpr bool use_rows_kernels(const int64_t N, const int64_t M) {
    return M % 32 == 0 && N >= 16 && N * M > 512;
}
#endif

/**
 * Fewest items the shared-memory kernels are used for. They run one block per item, so a small batch leaves most of the
 * GPU idle; from about one item per compute unit on they match the global-memory forward and beat the backward.
 */
constexpr int64_t kMinSharedItems = 64;

/**
 * Launches the shared-memory kernel with one block per item, or the global-memory one, which spreads an item over many
 * blocks, when there are few items or one needs more than the default shared memory. A larger request would only reduce
 * how many blocks run at once.
 *
 * @param smem_elements  Elements of shared memory the shared kernel needs per item.
 * @param work           Elements the global kernel computes per item, one per thread.
 */
template <typename scalar_t, typename Fn, typename... Args>
void launch_items(const Kernel<Fn> shared, const Kernel<Fn> global, const int64_t B, const int64_t smem_elements,
                  const int64_t work, const Stream stream, const Args... args) {
    constexpr Dim3 block(kPairwiseL1Threads);
    const size_t smem = static_cast<size_t>(smem_elements) * sizeof(scalar_t);
    if (B >= kMinSharedItems && smem <= DEFAULT_SMEM_PER_BLOCK) {
        launch_kernel_split(shared, 1, B, 1, block, smem, stream, args...);
        return;
    }
    const int64_t blocks = (work + kPairwiseL1Threads - 1) / kPairwiseL1Threads;
    launch_kernel_split(global, blocks, B, 1, block, 0, stream, args...);
}

} // namespace

Tensor pairwise_l1(const Tensor& input) {
    check_pairwise_l1_input(input);
    KERNELKIT_CHECK(input.is_cuda(), "kernelkit::pairwise_l1: input must be a GPU tensor");

    const Tensor p = torch::stable::contiguous(input);
    const int64_t B = p.size(0);
    const int64_t N = p.size(1);
    const int64_t M = p.size(2);
    if (p.numel() == 0) {
        return torch::stable::new_zeros(p, {B, N, N});
    }
    Tensor d = torch::stable::new_empty(p, {B, N, N});

    const int device = p.get_device_index();
    const torch::stable::accelerator::DeviceGuard device_guard(device);
    const ContextGuard context_guard(device);
    const Stream stream = current_stream(device);

#if defined(KERNELKIT_CUDA_BACKEND)
    if (p.scalar_type() == torch::headeronly::ScalarType::Float && use_rows_kernels(N, M)) {
        const auto& kernels = pairwise_l1_rows_kernels();
        const int64_t work = N * ((N + 31) / 32 * 32);
        launch_items<float>(kernels.shared, kernels.global, B, N * M, work, stream, p.const_data_ptr<float>(),
                            d.mutable_data_ptr<float>(), N, M);
        return d;
    }
#endif

    const auto run = [&]<typename scalar_t>() {
        const auto& kernels = pairwise_l1_kernels<scalar_t>();
        launch_items<scalar_t>(kernels.forward_shared, kernels.forward_global, B, N * M, N * N, stream,
                               p.const_data_ptr<scalar_t>(), d.mutable_data_ptr<scalar_t>(), N, M);
    };
    if (p.scalar_type() == torch::headeronly::ScalarType::Double) {
        run.template operator()<double>();
    } else {
        run.template operator()<float>();
    }
    return d;
}

Tensor pairwise_l1_backward(const Tensor& grad_output, const Tensor& input) {
    check_pairwise_l1_backward_inputs(grad_output, input);
    KERNELKIT_CHECK(input.is_cuda() && grad_output.is_cuda() &&
                        input.get_device_index() == grad_output.get_device_index(),
                    "kernelkit::pairwise_l1_backward: grad_output and input must be on the same GPU");

    const Tensor p = torch::stable::contiguous(input);
    const Tensor g = torch::stable::contiguous(grad_output);
    const int64_t B = p.size(0);
    const int64_t N = p.size(1);
    const int64_t M = p.size(2);
    Tensor o = torch::stable::new_empty(p, {B, N, M});
    if (p.numel() == 0) {
        return o;
    }

    const int device = p.get_device_index();
    const torch::stable::accelerator::DeviceGuard device_guard(device);
    const ContextGuard context_guard(device);
    const Stream stream = current_stream(device);

    const auto run = [&]<typename scalar_t>() {
        const auto& kernels = pairwise_l1_kernels<scalar_t>();
        launch_items<scalar_t>(kernels.backward_shared, kernels.backward_global, B, N * M + N * N, N * M, stream,
                               p.const_data_ptr<scalar_t>(), g.const_data_ptr<scalar_t>(),
                               o.mutable_data_ptr<scalar_t>(), N, M);
    };
    if (p.scalar_type() == torch::headeronly::ScalarType::Double) {
        run.template operator()<double>();
    } else {
        run.template operator()<float>();
    }
    return o;
}

} // namespace kernelkit
