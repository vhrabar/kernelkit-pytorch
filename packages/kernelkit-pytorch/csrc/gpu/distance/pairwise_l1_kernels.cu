#include <gpu/distance/entry_points.h>
#include <gpu/utils/device_runtime.h>

#if defined(KERNELKIT_CUDA_BACKEND)
#include <kernelkit/cuda/l1_tile.cuh>
#endif

#include <cstdint>
#include <type_traits>

// Device code only. The host side that picks and launches these is pairwise_l1.cpp.
//
// Each kernel comes in two forms. The shared one runs one block per item and copies the item's tokens to shared memory.
// The global one reads the tokens in place and spreads one item over many blocks, for small batches and large items.
// Item b is grid row b in both.

namespace kernelkit {

namespace {

/// The shared form's items fit in shared memory, so int indexes them; a global one can have over 2^31 pairs.
template <bool kShared>
using index_t = std::conditional_t<kShared, int, int64_t>;

/**
 * Pairwise L1 distances within each item: d[i,j] = sum_c |p[i,c] - p[j,c]|.
 *
 * Only j >= i is computed; the other half is its mirror image.
 *
 * @param p         Tokens, contiguous (B, N, M).
 * @param d         Distances, contiguous (B, N, N); written in full.
 * @param block_y0  Grid row of the launch's first block.
 */
template <typename scalar_t, bool kShared>
__device__ __forceinline__ void forward_kernel(const scalar_t* __restrict__ p, scalar_t* __restrict__ d,
                                               const int64_t N_, const int64_t M_, const unsigned int block_y0) {
    using idx_t = index_t<kShared>;
    extern __shared__ __align__(sizeof(double)) unsigned char smem_raw[];
    const auto N = static_cast<idx_t>(N_);
    const auto M = static_cast<idx_t>(M_);
    const int64_t item = static_cast<int64_t>(block_y0) + blockIdx.y;
    const scalar_t* tokens = p + item * N_ * M_;
    scalar_t* out = d + item * N_ * N_;

    idx_t first = threadIdx.x;
    idx_t step = blockDim.x;
    if constexpr (kShared) {
        auto* s = reinterpret_cast<scalar_t*>(smem_raw);
        for (int e = threadIdx.x; e < N * M; e += blockDim.x) {
            s[e] = tokens[e];
        }
        __syncthreads();
        tokens = s;
    } else {
        first += static_cast<idx_t>(blockIdx.x) * blockDim.x;
        step = N * N; // one pair per thread
    }

    for (idx_t e = first; e < N * N; e += step) {
        const idx_t i = e / N;
        const idx_t j = e % N;
        if (j < i) {
            continue;
        }
        const scalar_t* a = tokens + i * M;
        const scalar_t* b = tokens + j * M;
        scalar_t sum = 0;
        for (idx_t c = 0; c < M; ++c) {
            sum += fabs(a[c] - b[c]);
        }
        out[i * N + j] = sum;
        out[j * N + i] = sum;
    }
}

#if defined(KERNELKIT_CUDA_BACKEND)
/**
 * The same distances as @ref forward_kernel in float32, but 32 per warp instead of one per thread.
 *
 * With a multiple of 32 values per token, neighbouring threads of forward_kernel read from the same memory bank.
 */
template <bool kShared>
__device__ __forceinline__ void forward_rows_kernel(const float* __restrict__ p, float* __restrict__ d,
                                                    const int64_t N_, const int64_t M_, const unsigned int block_y0) {
    using idx_t = index_t<kShared>;
    extern __shared__ __align__(sizeof(double)) unsigned char smem_raw[];
    const auto N = static_cast<idx_t>(N_);
    const auto M = static_cast<idx_t>(M_);
    const int64_t item = static_cast<int64_t>(block_y0) + blockIdx.y;
    const float* tokens = p + item * N_ * M_;
    float* out = d + item * N_ * N_;

    // One task per token i and group of 32 tokens j.
    const unsigned int lane = threadIdx.x % 32;
    const idx_t groups = (N + 31) / 32;
    const idx_t tasks = N * groups;
    idx_t first = threadIdx.x / 32;
    idx_t step = blockDim.x / 32;
    if constexpr (kShared) {
        auto* s = reinterpret_cast<float*>(smem_raw);
        for (int e = threadIdx.x; e < N * M; e += blockDim.x) {
            s[e] = tokens[e];
        }
        __syncthreads();
        tokens = s;
    } else {
        first += static_cast<idx_t>(blockIdx.x) * step;
        step = tasks;
    }

    for (idx_t task = first; task < tasks; task += step) {
        const idx_t i = task / groups;
        const idx_t j0 = task % groups * 32;
        if (j0 + 32 <= i) {
            continue;
        }
        const int count = N - j0 < 32 ? static_cast<int>(N - j0) : 32;
        const float sum = cuda::detail::l1_row<1>(tokens + i * M, tokens + j0 * M, count, M, lane);
        const idx_t j = j0 + lane;
        if (j >= i && j < N) {
            out[i * N + j] = sum;
            out[j * N + i] = sum;
        }
    }
}
#endif

/**
 * Backward of @ref forward_kernel: o[i,c] = sum_j (g[i,j] + g[j,i]) * sign(p[i,c] - p[j,c]), with sign(0) = 0.
 *
 * @param p         Tokens, contiguous (B, N, M).
 * @param g         Gradient of the distances, contiguous (B, N, N). It need not be symmetric.
 * @param o         Gradient of the tokens, contiguous (B, N, M); written in full.
 * @param block_y0  Grid row of the launch's first block.
 */
template <typename scalar_t, bool kShared>
__device__ __forceinline__ void backward_kernel(const scalar_t* __restrict__ p, const scalar_t* __restrict__ g,
                                                scalar_t* __restrict__ o, const int64_t N_, const int64_t M_,
                                                const unsigned int block_y0) {
    using idx_t = index_t<kShared>;
    extern __shared__ __align__(sizeof(double)) unsigned char smem_raw[];
    const auto N = static_cast<idx_t>(N_);
    const auto M = static_cast<idx_t>(M_);
    const int64_t item = static_cast<int64_t>(block_y0) + blockIdx.y;
    const scalar_t* tokens = p + item * N_ * M_;
    const scalar_t* grad = g + item * N_ * N_;
    scalar_t* out = o + item * N_ * M_;

    idx_t first = threadIdx.x;
    idx_t step = blockDim.x;
    if constexpr (kShared) {
        auto* s = reinterpret_cast<scalar_t*>(smem_raw);
        scalar_t* s_grad = s + N * M;
        for (int e = threadIdx.x; e < N * M; e += blockDim.x) {
            s[e] = tokens[e];
        }
        for (int e = threadIdx.x; e < N * N; e += blockDim.x) {
            s_grad[e] = grad[e] + grad[(e % N) * N + e / N];
        }
        __syncthreads();
        tokens = s;
        grad = s_grad; // already symmetrised
    } else {
        first += static_cast<idx_t>(blockIdx.x) * blockDim.x;
        step = N * M; // one element per thread
    }

    for (idx_t e = first; e < N * M; e += step) {
        const idx_t i = e / M;
        const idx_t c = e % M;
        const scalar_t a = tokens[e];
        scalar_t sum = 0;
        for (idx_t j = 0; j < N; ++j) {
            const scalar_t b = tokens[j * M + c];
            scalar_t w = grad[i * N + j];
            if constexpr (!kShared) {
                w += grad[j * N + i];
            }
            sum += a > b ? w : (a < b ? -w : scalar_t(0));
        }
        out[e] = sum;
    }
}

} // namespace

// The z index launch_kernel_split passes is always 0 here: the items are laid out along y.
#define KERNELKIT_PAIRWISE_L1_DEFINE(form, kShared, scalar_t, suffix)                                                  \
    extern "C" __global__ void kernelkit_pairwise_l1_##form##_##suffix(                                                \
        const scalar_t* __restrict__ p, scalar_t* __restrict__ d, const int64_t N, const int64_t M,                    \
        const unsigned int /*block_z0*/, const unsigned int block_y0) {                                                \
        forward_kernel<scalar_t, kShared>(p, d, N, M, block_y0);                                                       \
    }                                                                                                                  \
    extern "C" __global__ void kernelkit_pairwise_l1_backward_##form##_##suffix(                                       \
        const scalar_t* __restrict__ p, const scalar_t* __restrict__ g, scalar_t* __restrict__ o, const int64_t N,     \
        const int64_t M, const unsigned int /*block_z0*/, const unsigned int block_y0) {                               \
        backward_kernel<scalar_t, kShared>(p, g, o, N, M, block_y0);                                                   \
    }
#define KERNELKIT_PAIRWISE_L1_DEFINE_FOR_DTYPE(scalar_t, suffix)                                                       \
    KERNELKIT_PAIRWISE_L1_DEFINE(shared, true, scalar_t, suffix)                                                       \
    KERNELKIT_PAIRWISE_L1_DEFINE(global, false, scalar_t, suffix)
KERNELKIT_PAIRWISE_L1_FOR_EACH_DTYPE(KERNELKIT_PAIRWISE_L1_DEFINE_FOR_DTYPE)

#if defined(KERNELKIT_CUDA_BACKEND)
#define KERNELKIT_PAIRWISE_L1_DEFINE_ROWS(form, kShared)                                                               \
    extern "C" __global__ void kernelkit_pairwise_l1_rows_##form##_f32(                                                \
        const float* __restrict__ p, float* __restrict__ d, const int64_t N, const int64_t M,                          \
        const unsigned int /*block_z0*/, const unsigned int block_y0) {                                                \
        forward_rows_kernel<kShared>(p, d, N, M, block_y0);                                                            \
    }
KERNELKIT_PAIRWISE_L1_DEFINE_ROWS(shared, true)
KERNELKIT_PAIRWISE_L1_DEFINE_ROWS(global, false)
#endif

// The launch is checked against the aliases only, so check the aliases against the definitions. Not on MSVC, where the
// type of an extern "C" __global__ function does not compare equal even when the parameters match.
#if !defined(_MSC_VER)
#define KERNELKIT_PAIRWISE_L1_CHECK(File, name, ...)                                                                   \
    static_assert(std::is_same_v<decltype(name), __VA_ARGS__>, #name " does not match its alias");
#define KERNELKIT_PAIRWISE_L1_CHECK_FOR_DTYPE(scalar_t, suffix)                                                        \
    KERNELKIT_PAIRWISE_L1_ENTRY_POINTS(KERNELKIT_PAIRWISE_L1_CHECK, scalar_t, suffix)
KERNELKIT_PAIRWISE_L1_FOR_EACH_DTYPE(KERNELKIT_PAIRWISE_L1_CHECK_FOR_DTYPE)
#if defined(KERNELKIT_CUDA_BACKEND)
KERNELKIT_PAIRWISE_L1_ROWS_ENTRY_POINTS(KERNELKIT_PAIRWISE_L1_CHECK)
#endif
#endif

} // namespace kernelkit
