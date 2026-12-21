#include "ops.h"

#include <compat/check.h>
#include <compat/grain_size.h>
#include <distance_checks.h>
#include <torch/csrc/stable/ops.h>
#include <torch/headeronly/core/ScalarType.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace kernelkit {

namespace {

/// Rows worth handing to one thread, when each costs N * M operations.
int64_t row_grain(const int64_t N, const int64_t M) {
    return std::max<int64_t>(1, kGrainSize / (N * M));
}

/**
 * @p w times the sign of @p diff, where the sign of 0 and of NaN is 0.
 *
 * Done on the bits because GCC does not vectorise the plain form: comparing floats may raise an exception flag on NaN,
 * so it keeps the branches.
 */
template <typename scalar_t>
scalar_t apply_sign(const scalar_t w, const scalar_t diff) {
    using bits_t = std::conditional_t<sizeof(scalar_t) == 8, uint64_t, uint32_t>;
    constexpr bits_t kSign = bits_t(1) << (sizeof(scalar_t) * 8 - 1);
    constexpr auto kInf = std::bit_cast<bits_t>(std::numeric_limits<scalar_t>::infinity());
    const auto bits = std::bit_cast<bits_t>(diff);
    const bits_t magnitude = bits & ~kSign;
    // True for magnitudes in [1, kInf], so neither for 0, which wraps around, nor for NaN, which is above kInf.
    const bits_t keep = magnitude - 1 < kInf ? ~bits_t(0) : bits_t(0);
    return std::bit_cast<scalar_t>((std::bit_cast<bits_t>(w) ^ (bits & kSign)) & keep);
}

/**
 * Pairwise L1 distances within each item, parallel over the B * N output rows.
 *
 * The tokens are transposed to (B, M, N) first, so that the inner loop runs over j and each step is independent: the
 * compiler vectorises that without having to reorder a floating-point sum. Every row is computed in full; mirroring
 * one half of d writes down its columns, which measured no faster.
 */
template <typename scalar_t>
void forward(const scalar_t* p, scalar_t* d, const int64_t B, const int64_t N, const int64_t M) {
    std::vector<scalar_t> transposed(static_cast<size_t>(B * N * M));
    scalar_t* t = transposed.data();
    torch::stable::parallel_for(0, B, row_grain(N, M), [&](const int64_t begin, const int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t c = 0; c < M; ++c) {
                    t[(b * M + c) * N + i] = p[(b * N + i) * M + c];
                }
            }
        }
    });

    torch::stable::parallel_for(0, B * N, row_grain(N, M), [&](const int64_t begin, const int64_t end) {
        for (int64_t k = begin; k < end; ++k) {
            const scalar_t* item = t + k / N * M * N;
            const int64_t i = k % N;
            scalar_t* row = d + k * N;
            std::fill(row, row + N, scalar_t(0));
            for (int64_t c = 0; c < M; ++c) {
                const scalar_t* column = item + c * N;
                const scalar_t a = column[i];
                for (int64_t j = 0; j < N; ++j) {
                    row[j] += std::abs(a - column[j]);
                }
            }
        }
    });
}

/// Backward of @ref forward: o[i,c] = sum_j (g[i,j] + g[j,i]) * sign(p[i,c] - p[j,c]), parallel over the rows of o.
template <typename scalar_t>
void backward(const scalar_t* p, const scalar_t* g, scalar_t* o, const int64_t B, const int64_t N, const int64_t M) {
    torch::stable::parallel_for(0, B * N, row_grain(N, M), [&](const int64_t begin, const int64_t end) {
        for (int64_t k = begin; k < end; ++k) {
            const scalar_t* item = p + k / N * N * M;
            const scalar_t* grad = g + k / N * N * N;
            const int64_t i = k % N;
            const scalar_t* a = item + i * M;
            scalar_t* row = o + k * M;
            std::fill(row, row + M, scalar_t(0));
            for (int64_t j = 0; j < N; ++j) {
                const scalar_t* b = item + j * M;
                const scalar_t w = grad[i * N + j] + grad[j * N + i];
                for (int64_t c = 0; c < M; ++c) {
                    row[c] += apply_sign(w, a[c] - b[c]);
                }
            }
        }
    });
}

} // namespace

Tensor pairwise_l1_cpu(const Tensor& input) {
    check_pairwise_l1_input(input);
    const Tensor p = torch::stable::contiguous(input);
    const int64_t B = p.size(0);
    const int64_t N = p.size(1);
    const int64_t M = p.size(2);
    if (p.numel() == 0) {
        return torch::stable::new_zeros(p, {B, N, N});
    }
    Tensor d = torch::stable::new_empty(p, {B, N, N});
    if (p.scalar_type() == torch::headeronly::ScalarType::Double) {
        forward(p.const_data_ptr<double>(), d.mutable_data_ptr<double>(), B, N, M);
    } else {
        forward(p.const_data_ptr<float>(), d.mutable_data_ptr<float>(), B, N, M);
    }
    return d;
}

Tensor pairwise_l1_backward_cpu(const Tensor& grad_output, const Tensor& input) {
    check_pairwise_l1_backward_inputs(grad_output, input);
    const Tensor p = torch::stable::contiguous(input);
    const Tensor g = torch::stable::contiguous(grad_output);
    const int64_t B = p.size(0);
    const int64_t N = p.size(1);
    const int64_t M = p.size(2);
    Tensor o = torch::stable::new_empty(p, {B, N, M});
    if (p.numel() == 0) {
        return o;
    }
    if (p.scalar_type() == torch::headeronly::ScalarType::Double) {
        backward(p.const_data_ptr<double>(), g.const_data_ptr<double>(), o.mutable_data_ptr<double>(), B, N, M);
    } else {
        backward(p.const_data_ptr<float>(), g.const_data_ptr<float>(), o.mutable_data_ptr<float>(), B, N, M);
    }
    return o;
}

} // namespace kernelkit
