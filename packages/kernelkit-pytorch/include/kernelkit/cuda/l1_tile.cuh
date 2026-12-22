#ifndef KERNELKIT_PUBLIC_CUDA_L1_TILE_CUH
#define KERNELKIT_PUBLIC_CUDA_L1_TILE_CUH

#include <cuda_runtime.h>

#include <cuda_fp16.h>

#include <type_traits>

/**
 * L1 distances between two tiles of tokens in shared memory, to inline into other CUDA kernels; shipped in the wheel,
 * see kernelkit.get_include().
 *
 * Header-only device code: it needs neither torch nor KernelKit at run time. CUDA only, since it relies on warps of 32.
 *
 * Every thread of the block has to call these functions, and the block size has to be a multiple of 32. The caller
 * synchronizes the block before the call, so that the inputs are visible, and after it, before reading the outputs.
 */

namespace kernelkit::cuda {

namespace detail {

__device__ __forceinline__ float to_float(const float x) {
    return x;
}

__device__ __forceinline__ float to_float(const __half x) {
    return __half2float(x);
}

/// How many consecutive features a lane handles at once: two, in one 32-bit load, for float16 rows that allow it.
template <int K, typename T>
inline constexpr int kFeatures = std::is_same_v<T, __half> && K % 64 == 0 ? 2 : 1;

/// The features one lane handles at once.
template <int F>
struct Features {
    float v[F];
};

template <int F, typename T>
__device__ __forceinline__ Features<F> load(const T* p) {
    if constexpr (F == 2) {
        const __half2 h = *reinterpret_cast<const __half2*>(p);
        return {{__low2float(h), __high2float(h)}};
    } else {
        return {{to_float(*p)}};
    }
}

/// g * sign(d), with sign(0) = 0.
__device__ __forceinline__ float signed_grad(const float g, const float d) {
    return d > 0.0f ? g : (d < 0.0f ? -g : 0.0f);
}

/**
 * Sums 32 values over the warp at once: lane l returns the sum of v[l] over all lanes. Takes 31 shuffles, where 32
 * separate reductions would take 160.
 */
__device__ __forceinline__ float warp_sum_transposed(float (&v)[32], const unsigned int lane) {
#pragma unroll
    for (int half = 16; half > 0; half >>= 1) {
        const bool upper = (lane & half) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float keep = upper ? v[k + half] : v[k];
            const float send = upper ? v[k] : v[k + half];
            v[k] = keep + __shfl_xor_sync(0xffffffffu, send, half);
        }
    }
    return v[0];
}

/**
 * L1 distances of one token to up to 32 others, computed by a whole warp: lane l returns the distance to b[l].
 *
 * The lanes split the features, so one load reads 32 neighbours from different memory banks; one pair per lane would
 * read a column, which can sit in a single bank.
 *
 * @tparam F     Features a lane handles at once, see @ref kFeatures.
 * @param a      The token [K].
 * @param b      The others [count, K].
 * @param count  How many there are; lanes from @p count on return 0.
 * @param K      Features per token.
 * @param lane   Lane of the calling thread.
 */
template <int F, typename T, typename idx_t>
__device__ __forceinline__ float l1_row(const T* __restrict__ a, const T* __restrict__ b, const int count,
                                        const idx_t K, const unsigned int lane) {
    float sums[32] = {};
    for (idx_t c = lane * F; c < K; c += 32 * F) {
        const auto x = load<F>(a + c);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (j < count) {
                const auto y = load<F>(b + j * K + c);
#pragma unroll
                for (int f = 0; f < F; ++f) {
                    sums[j] += fabsf(x.v[f] - y.v[f]);
                }
            }
        }
    }
    return warp_sum_transposed(sums, lane);
}

} // namespace detail

/**
 * L1 distances between the tokens of two tiles: d[i,j] = sum_c |a[i,c] - b[j,c]|.
 *
 * For a weighted distance with weights w >= 0, pass tokens that are already multiplied by w.
 *
 * @tparam M Tokens in @p a.
 * @tparam N Tokens in @p b, a multiple of 32.
 * @tparam K Features per token. For float16, multiples of 64 are the fastest.
 * @tparam T float or __half.
 * @param d  Distances [M, N]; written in full.
 * @param a  First tile [M, K], aligned to 4 bytes.
 * @param b  Second tile [N, K], aligned to 4 bytes.
 */
template <int M, int N, int K, typename T>
__device__ __forceinline__ void l1_tile(float* __restrict__ d, const T* __restrict__ a, const T* __restrict__ b) {
    static_assert(N % 32 == 0, "N must be a multiple of 32");
    constexpr int F = detail::kFeatures<K, T>;
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int warps = blockDim.x / 32;

    // A warp computes 32 distances of one row at a time.
    for (unsigned int task = threadIdx.x / 32; task < M * (N / 32); task += warps) {
        const unsigned int i = task / (N / 32);
        const unsigned int j0 = task % (N / 32) * 32;
        d[i * N + j0 + lane] = detail::l1_row<F>(a + i * K, b + j0 * K, 32, K, lane);
    }
}

/**
 * Backward of @ref l1_tile, with sign(0) = 0:
 * da[i,c] = sum_j g[i,j] * sign(a[i,c] - b[j,c]) and db[j,c] = -sum_i g[i,j] * sign(a[i,c] - b[j,c]).
 *
 * @tparam M     Tokens in @p a.
 * @tparam N     Tokens in @p b.
 * @tparam K     Features per token. For float16, multiples of 64 are the fastest.
 * @tparam ADD_A Whether to add to @p da instead of overwriting it.
 * @tparam ADD_B Whether to add to @p db instead of overwriting it.
 * @tparam T     float or __half.
 * @tparam G     float or __half.
 * @param da     Gradient of @p a [M, K].
 * @param db     Gradient of @p b [N, K].
 * @param g      Gradient of the distances [M, N].
 * @param a      First tile [M, K], aligned to 4 bytes.
 * @param b      Second tile [N, K], aligned to 4 bytes.
 */
template <int M, int N, int K, bool ADD_A = false, bool ADD_B = false, typename T, typename G>
__device__ __forceinline__ void l1_tile_backward(float* __restrict__ da, float* __restrict__ db,
                                                 const G* __restrict__ g, const T* __restrict__ a,
                                                 const T* __restrict__ b) {
    constexpr int F = detail::kFeatures<K, T>;
    const unsigned int warp = threadIdx.x / 32;
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int warps = blockDim.x / 32;

    // A warp handles one token of the output, its lanes split the features as in l1_tile.
    for (unsigned int i = warp; i < M; i += warps) {
        for (unsigned int c = lane * F; c < K; c += 32 * F) {
            const auto x = detail::load<F>(a + i * K + c);
            float sum[F] = {};
            for (unsigned int j = 0; j < N; ++j) {
                const auto y = detail::load<F>(b + j * K + c);
                const float w = detail::to_float(g[i * N + j]);
#pragma unroll
                for (int f = 0; f < F; ++f) {
                    sum[f] += detail::signed_grad(w, x.v[f] - y.v[f]);
                }
            }
#pragma unroll
            for (int f = 0; f < F; ++f) {
                da[i * K + c + f] = ADD_A ? da[i * K + c + f] + sum[f] : sum[f];
            }
        }
    }
    for (unsigned int j = warp; j < N; j += warps) {
        for (unsigned int c = lane * F; c < K; c += 32 * F) {
            const auto y = detail::load<F>(b + j * K + c);
            float sum[F] = {};
            for (unsigned int i = 0; i < M; ++i) {
                const auto x = detail::load<F>(a + i * K + c);
                const float w = detail::to_float(g[i * N + j]);
#pragma unroll
                for (int f = 0; f < F; ++f) {
                    sum[f] += detail::signed_grad(w, y.v[f] - x.v[f]);
                }
            }
#pragma unroll
            for (int f = 0; f < F; ++f) {
                db[j * K + c + f] = ADD_B ? db[j * K + c + f] + sum[f] : sum[f];
            }
        }
    }
}

} // namespace kernelkit::cuda

#endif // KERNELKIT_PUBLIC_CUDA_L1_TILE_CUH
