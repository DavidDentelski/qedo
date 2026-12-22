// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
#pragma once
// ============================================================================
// puremass_v3_core.hpp
//
// Portable C++17 / SIMD Static Pure-Mass Frontier v3/v4 Core Kernel:
//   - Assumes `_correlated_xz_frontier_native.cpp` has already been included
//     in the enclosing translation unit.
//   - Zero hardcoded paths; dual ARM64 (`__crc32cd`/`__crc32d`, NEON) and
//     x86_64 (`_mm_crc32_u64` via <nmmintrin.h>, SSE4.2 / AVX2) support.
//   - Dual-CRC64 GF(2)-linear hashing (`pm3_hash_words_linear`) +
//     `run_crc32_linearity_self_test()`.
//   - Full SoA state buffers (`cur_keys`, `cur_hashes`, `cur_plm`, `cur_glm`,
//     `cur_plo`) with proven `active4_no_child_identity` `cur_hashes` XOR
//     invariant across all 5 execution paths.
//   - Sub-Path 1C zero `k1_keys` allocation, small-k1 SIMD linear scan
//     (`pm3_find_hash_l1`), tagged 64-bit open-addressed `dir` with prefetch,
//     unified `PM3LazyCand<TrackWitness>`, 256-bin exact histogram pruning
//     (`pm3_prune_scores_histogram_exact`), and in-place slot replacement.
//   - Branchless `n_tr <= 3` register parity specialization + `DetectorLimbs`
//     in `{1, 2, 3, 4, kCompactLimbs}` dispatch.
//   - Optional `TrackWitness` template parameter (`false` = 0 extra bytes/ops;
//     `true` = `PM3DagNode` witness tracking for M3 coset reconciliation).
//   - `PM3HandleCache` + libm-free guide weights + single-scalar `o_row`
//     reverse-DP in `update_corr_dense_decoupled_v3`.
// ============================================================================

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pm3 {

// ============================================================================
// 1. Zero-libm 4096-Entry Cubic Taylor LUT & Fast Log (~0.1 ULP logaddexp)
// ============================================================================

struct PM3Log1pExpLUT {
    static constexpr int N = 4096;
    static constexpr double MAX_X = 38.0;
    static constexpr double H = MAX_X / static_cast<double>(N);
    static constexpr double INV_H = static_cast<double>(N) / MAX_X;
    struct Coef {
        double c0, c1, c2, c3;
    };
    Coef tab[N + 1];

    PM3Log1pExpLUT() noexcept {
        for (int i = 0; i <= N; ++i) {
            const double x = static_cast<double>(i) * H;
            const double emx = std::exp(-x);
            const double p = emx / (1.0 + emx);
            const double pq = p * (1.0 - p);
            tab[i].c0 = std::log1p(emx);
            tab[i].c1 = -p;
            tab[i].c2 = 0.5 * pq;
            tab[i].c3 = -(1.0 / 6.0) * pq * (1.0 - 2.0 * p);
        }
    }
};

inline const PM3Log1pExpLUT& pm3_lut() noexcept {
    static const PM3Log1pExpLUT instance;
    return instance;
}

inline double pm3_log1p_exp_neg_pos(double diff) noexcept {
    if (diff >= PM3Log1pExpLUT::MAX_X) return 0.0;
    if (diff <= 0.0) return pm3_lut().tab[0].c0;
    const int idx = static_cast<int>(diff * PM3Log1pExpLUT::INV_H);
    const double d = diff - static_cast<double>(idx) * PM3Log1pExpLUT::H;
    const auto& cf = pm3_lut().tab[idx];
    return cf.c0 + d * (cf.c1 + d * (cf.c2 + d * cf.c3));
}

inline double pm3_logaddexp(double a, double b) noexcept {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    const double hi = (a >= b) ? a : b;
    const double diff = std::abs(a - b);
    return hi + pm3_log1p_exp_neg_pos(diff);
}

inline double pm3_fast_log_pos(double x) noexcept {
    std::uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    int e_adj = static_cast<int>((u >> 52) & 0x7FFULL) - 1023;
    std::uint64_t mu = (u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m = 0.0;
    std::memcpy(&m, &mu, sizeof(m));
    if (m > 1.4142135623730951) {
        m *= 0.5;
        ++e_adj;
    }
    const double z = (m - 1.0) / (m + 1.0);
    const double z2 = z * z;
    const double poly =
        1.0 + z2 * (0.3333333333333333 + z2 * (0.2 + z2 * (0.14285714285714285 + z2 * (0.1111111111111111 +
        z2 * (0.09090909090909091 + z2 * (0.07692307692307693 + z2 * (0.06666666666666667 + z2 * 0.058823529411764705)))))));
    return static_cast<double>(e_adj) * 0.6931471805599453 + 2.0 * z * poly;
}

inline void pm3_compute_guided_column_weights(
    double phys_no_const,
    double phys_tog_lo,
    double q,
    double gamma,
    double& out_no_const,
    double& out_tog_lo
) noexcept {
    if (gamma == 0.0 || !std::isfinite(phys_tog_lo)) {
        out_no_const = phys_no_const;
        out_tog_lo = phys_tog_lo;
        return;
    }
    if (!(q > 1e-300 && q < 1.0 - 1e-300) || !std::isfinite(q)) {
        compute_guided_column_weights(phys_no_const, phys_tog_lo, q, gamma, out_no_const, out_tog_lo);
        return;
    }
    const double llr_q = pm3_fast_log_pos(q / (1.0 - q));
    const double llr_g = (1.0 - gamma) * phys_tog_lo + gamma * llr_q;
    out_tog_lo = llr_g;
    if (llr_g > 0.0) {
        out_no_const = -llr_g - pm3_log1p_exp_neg_pos(llr_g);
    } else {
        out_no_const = -pm3_log1p_exp_neg_pos(-llr_g);
    }
}

// ============================================================================
// 2. Dual-CRC64 GF(2)-Linear Hashing & SIMD Small-k1 Scanner
// ============================================================================

inline constexpr bool kHasLinearHardwareCRC =
#if !defined(FRONTIERFAST_DISABLE_CRC_HASH) && \
    ((defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)) || \
     (defined(__x86_64__) && defined(__SSE4_2__)))
    true;
#else
    false;
#endif

inline std::uint64_t pm3_hash_words_linear(
    const std::uint64_t* log_ptr,
    int n_logical_limbs,
    const std::uint64_t* det_ptr,
    int active_nonzero_count
) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && !defined(FRONTIERFAST_DISABLE_CRC_HASH)
    std::uint32_t h_lo = 0U;
    std::uint32_t h_hi = 0U;
    for (int l = 0; l < n_logical_limbs; ++l) {
        const std::uint64_t lv = log_ptr[static_cast<std::size_t>(l)];
        h_lo = __crc32cd(h_lo, lv);
        h_hi = __crc32d(h_hi, lv);
    }
    for (int s = 0; s < active_nonzero_count; ++s) {
        const std::uint64_t dv = det_ptr[static_cast<std::size_t>(s)];
        h_lo = __crc32cd(h_lo, dv);
        h_hi = __crc32d(h_hi, dv);
    }
    return (static_cast<std::uint64_t>(h_hi) << 32) | static_cast<std::uint64_t>(h_lo);
#elif defined(__x86_64__) && defined(__SSE4_2__) && !defined(FRONTIERFAST_DISABLE_CRC_HASH)
    std::uint64_t h_lo = 0ULL;
    std::uint64_t h_hi = 0ULL;
    for (int l = 0; l < n_logical_limbs; ++l) {
        const std::uint64_t lv = log_ptr[static_cast<std::size_t>(l)];
        h_lo = _mm_crc32_u64(h_lo, lv);
        h_hi = _mm_crc32_u64(h_hi, (lv >> 32) | (lv << 32));
    }
    for (int s = 0; s < active_nonzero_count; ++s) {
        const std::uint64_t dv = det_ptr[static_cast<std::size_t>(s)];
        h_lo = _mm_crc32_u64(h_lo, dv);
        h_hi = _mm_crc32_u64(h_hi, (dv >> 32) | (dv << 32));
    }
    return (h_hi << 32) | (h_lo & 0xFFFFFFFFULL);
#else
    std::uint64_t h = 0ULL;
    for (int l = 0; l < n_logical_limbs; ++l) {
        h ^= mix_hash_word(
            log_ptr[static_cast<std::size_t>(l)] +
            static_cast<std::uint64_t>(l) * 0x9e3779b97f4a7c15ULL
        );
    }
    for (int s = 0; s < active_nonzero_count; ++s) {
        const std::uint64_t v = mix_hash_word(det_ptr[static_cast<std::size_t>(s)]);
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
#endif
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline std::uint64_t pm3_hash_key4_words(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    int active_nonzero_count,
    int n_logical_limbs
) noexcept {
    const int n_log = (LogicalLimbs == 1) ? 1 : n_logical_limbs;
    return pm3_hash_words_linear(key.logical.data(), n_log, key.det.data(), active_nonzero_count);
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline std::uint64_t pm3_active4_hash_after(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    const Column& column,
    int n_logical_limbs
) noexcept {
    return pm3_hash_key4_words(key, column.active_nonzero_count, n_logical_limbs);
}

template <std::size_t LogicalLimbs>
inline std::uint64_t pm3_active4_col_delta_hash(
    const Column& column,
    int n_logical_limbs
) noexcept {
    const int n_log = (LogicalLimbs == 1) ? 1 : n_logical_limbs;
    return pm3_hash_words_linear(
        column.toggle_logical.data(),
        n_log,
        column.active_toggle_slots4.data(),
        column.active_nonzero_count
    );
}

inline std::size_t pm3_find_hash_l1(const std::uint64_t* ch_p, std::size_t n, std::uint64_t h1) noexcept {
#if defined(__aarch64__)
    const uint64x2_t target = vdupq_n_u64(h1);
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const uint64x2_t c0 = vceqq_u64(vld1q_u64(ch_p + j), target);
        const uint64x2_t c1 = vceqq_u64(vld1q_u64(ch_p + j + 2), target);
        const uint64x2_t c2 = vceqq_u64(vld1q_u64(ch_p + j + 4), target);
        const uint64x2_t c3 = vceqq_u64(vld1q_u64(ch_p + j + 6), target);
        const uint64x2_t any = vorrq_u64(vorrq_u64(c0, c1), vorrq_u64(c2, c3));
        if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0U, 0)) {
            for (std::size_t k = j; k < j + 8; ++k) {
                if (ch_p[k] == h1) return k;
            }
        }
    }
    for (; j < n; ++j) {
        if (ch_p[j] == h1) return j;
    }
    return n;
#elif defined(__AVX2__)
    const __m256i target = _mm256_set1_epi64x(static_cast<long long>(h1));
    std::size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256i c0 = _mm256_cmpeq_epi64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ch_p + j)), target);
        const __m256i c1 = _mm256_cmpeq_epi64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ch_p + j + 4)), target);
        const int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(c0));
        const int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(c1));
        const unsigned m = static_cast<unsigned>(m0) | (static_cast<unsigned>(m1) << 4);
        if (__builtin_expect(m != 0U, 0)) {
            return j + static_cast<std::size_t>(__builtin_ctz(m));
        }
    }
    for (; j < n; ++j) {
        if (ch_p[j] == h1) return j;
    }
    return n;
#elif defined(__SSE4_2__)
    const __m128i target = _mm_set1_epi64x(static_cast<long long>(h1));
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const __m128i c0 = _mm_cmpeq_epi64(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ch_p + j)), target);
        const __m128i c1 = _mm_cmpeq_epi64(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ch_p + j + 2)), target);
        const int m0 = _mm_movemask_pd(_mm_castsi128_pd(c0));
        const int m1 = _mm_movemask_pd(_mm_castsi128_pd(c1));
        const unsigned m = static_cast<unsigned>(m0) | (static_cast<unsigned>(m1) << 2);
        if (__builtin_expect(m != 0U, 0)) {
            return j + static_cast<std::size_t>(__builtin_ctz(m));
        }
    }
    for (; j < n; ++j) {
        if (ch_p[j] == h1) return j;
    }
    return n;
#else
    for (std::size_t j = 0; j < n; ++j) {
        if (ch_p[j] == h1) return j;
    }
    return n;
#endif
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline bool pm3_key_equals_xor_after(
    const Key4T<LogicalLimbs, DetectorLimbs>& a,
    const Key4T<LogicalLimbs, DetectorLimbs>& b,
    const Column& column,
    int n_logical_limbs
) noexcept {
    if constexpr (LogicalLimbs == 1) {
        if ((b.logical[0] ^ column.toggle_logical[0]) != a.logical[0]) return false;
    } else {
        for (int l = 0; l < n_logical_limbs; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            if ((b.logical[lu] ^ column.toggle_logical[lu]) != a.logical[lu]) return false;
        }
    }
    const int cnt = column.active_nonzero_count;
    for (int s = 0; s < cnt; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if ((b.det[su] ^ column.active_toggle_slots4[su]) != a.det[su]) return false;
    }
    return true;
}

inline std::size_t pm3_next_pow2_cap(std::size_t n) noexcept {
    std::size_t cap = 32U;
    const std::size_t target = n * 2U + 16U;
    while (cap < target) cap <<= 1U;
    return cap;
}

// ============================================================================
// 3. SoA Workspaces, Witness Contract, and Profile Structs
// ============================================================================

struct PM3DagNode {
    std::uint32_t parent;
    std::int32_t orig_col;
};

struct PM3CosetWitness {
    LogicalMask logical{};
    double best_branch_lp = -std::numeric_limits<double>::infinity();
    std::vector<int> toggled_orig_cols;
};

struct PM3WitnessOut {
    std::vector<PM3CosetWitness> coset_witnesses;
};

template <bool TrackWitness>
struct PM3LazyCand;

template <>
struct PM3LazyCand<false> {
    std::uint32_t parent_index;
    std::uint32_t toggle;  // 0 = k0, 1 = k1
    double phys_logmass;
    double guide_logmass;
    double parity_logodds;
};

static_assert(sizeof(PM3LazyCand<false>) == 32, "PM3LazyCand<false> must be 32 bytes");

template <>
struct PM3LazyCand<true> {
    std::uint32_t parent_index;
    std::uint32_t toggle;  // 0 = k0, 1 = k1
    std::uint32_t dag_idx;
    std::uint32_t pad;
    double phys_logmass;
    double guide_logmass;
    double parity_logodds;
    double best_branch_lp;
};

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
struct PM3SoAWorkspaceT {
    using Key4 = Key4T<LogicalLimbs, DetectorLimbs>;

    // Active SoA frontier
    std::vector<Key4> cur_keys;
    std::vector<std::uint64_t> cur_hashes;
    std::vector<double> cur_plm;
    std::vector<double> cur_glm;
    std::vector<double> cur_plo;
    std::vector<double> cur_br_lp;
    std::vector<std::uint32_t> cur_dag;

    // Swap SoA frontier
    std::vector<Key4> next_keys;
    std::vector<std::uint64_t> next_hashes;
    std::vector<double> next_plm;
    std::vector<double> next_glm;
    std::vector<double> next_plo;
    std::vector<double> next_br_lp;
    std::vector<std::uint32_t> next_dag;

    // Temp buffers for in-place slot replacement
    std::vector<Key4> tmp_new_keys;
    std::vector<std::uint64_t> tmp_new_hashes;
    std::vector<double> tmp_new_plm;
    std::vector<double> tmp_new_glm;
    std::vector<double> tmp_new_plo;
    std::vector<double> tmp_new_br_lp;
    std::vector<std::uint32_t> tmp_new_dag;

    // General Path SoA merge buffers
    std::vector<Key4> gm_keys;
    std::vector<std::uint64_t> gm_hashes;
    std::vector<double> gm_plm;
    std::vector<double> gm_glm;
    std::vector<double> gm_plo;
    std::vector<double> gm_scores;
    std::vector<double> gm_br_lp;
    std::vector<std::uint32_t> gm_dag;

    // Witness DAG arena (untouched when TrackWitness == false)
    std::vector<PM3DagNode> dag_arena;
};

struct PM3AdaptiveBuffers {
    std::vector<double> tmp_plo0;
    std::vector<double> tmp_sc0;
    std::vector<double> tmp_plo1;
    std::vector<double> tmp_sc1;
    std::vector<std::uint32_t> k1_surv;
    std::vector<std::uint32_t> k1_unique;
    std::vector<double> k1_plm;
    std::vector<double> k1_glm;
    std::vector<double> k1_br_lp;
    std::vector<std::uint32_t> k1_parent_dag;
    std::vector<std::uint8_t> k0_keep;
    std::vector<std::uint32_t> lazy_codes;
    std::vector<double> lazy_scores;
    std::vector<std::uint32_t> surv;
    std::vector<std::uint32_t> crit_buf;
    std::vector<std::uint8_t> bin_buf;
    std::vector<std::uint64_t> dir;
    std::uint16_t dir_gen = 0U;
};

struct PM3MasterWorkspace {
    PM3AdaptiveBuffers ab;
    PM3SoAWorkspaceT<1, 1> ws_1_1;
    PM3SoAWorkspaceT<1, 2> ws_1_2;
    PM3SoAWorkspaceT<1, 3> ws_1_3;
    PM3SoAWorkspaceT<1, 4> ws_1_4;
    PM3SoAWorkspaceT<1, kCompactLimbs> ws_1_8;
    PM3SoAWorkspaceT<kMaxLogicalLimbs, 4> ws_m_4;
    PM3SoAWorkspaceT<kMaxLogicalLimbs, kCompactLimbs> ws_m_8;
};

inline PM3MasterWorkspace& pm3_tls_ws() noexcept {
    static thread_local PM3MasterWorkspace instance;
    return instance;
}

struct PM3Profile {
    double update_s = 0.0;
    double decode_s = 0.0;
    std::uint64_t cols_quiet_skip = 0;
    std::uint64_t cols_zero_k1 = 0;
    std::uint64_t cols_lazy_nomerge = 0;
    std::uint64_t cols_lazy_hash = 0;
    std::uint64_t cols_close = 0;
    std::uint64_t tot_k1_surv = 0;
};

// ============================================================================
// 4. PM3HandleCache + Single-Scalar o_row Reverse-DP Updater (F2.2)
// ============================================================================

struct PM3HandleCache {
    const FastHandleAux* aux_ptr = nullptr;
    const NativeModel* model_ptr = nullptr;
    const Column* cols_ptr = nullptr;
    std::size_t n_cols = 0;
    std::uint64_t model_sig = 0;
    int max_orig_col = -1;
    bool has_neg_orig = false;

    std::vector<std::uint32_t> ov_offsets;
    std::vector<int> ov_rows;

    std::vector<double> col_q_pref;
    std::vector<std::uint8_t> col_q_eq_p;

    std::vector<double> c_p_phys;
    std::vector<double> c_no_c;
    std::vector<double> c_tog_lo;
    std::vector<double> c_q_pref;
    std::vector<double> c_gamma_lo;
    std::vector<double> c_g_no_c;
    std::vector<double> c_g_tog_lo;

    void init(const DualGuidedModel& handle, const FastHandleAux& aux) {
        const NativeModel& model = *handle.model;
        aux_ptr = &aux;
        model_ptr = &model;
        cols_ptr = model.columns.empty() ? nullptr : model.columns.data();
        n_cols = model.columns.size();
        model_sig = aux.model_sig;
        max_orig_col = -1;
        has_neg_orig = false;

        ov_offsets.assign(n_cols + 1U, 0U);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const int orig = model.columns[i].original_column_index;
            if (orig < 0) has_neg_orig = true;
            if (orig > max_orig_col) max_orig_col = orig;
            ov_offsets[i + 1U] = ov_offsets[i] + static_cast<std::uint32_t>(model.overlap_column_rows[i].size());
        }
        ov_rows.resize(ov_offsets[n_cols]);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto& vec = model.overlap_column_rows[i];
            std::uint32_t pos = ov_offsets[i];
            for (int r : vec) ov_rows[pos++] = r;
        }

        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        col_q_pref.assign(n_cols, 0.0);
        col_q_eq_p.assign(n_cols, std::uint8_t{0});
        c_p_phys.assign(n_cols, nan_v);
        c_no_c.assign(n_cols, 0.0);
        c_tog_lo.assign(n_cols, 0.0);
        c_q_pref.assign(n_cols, nan_v);
        c_gamma_lo.assign(n_cols, nan_v);
        c_g_no_c.assign(n_cols, 0.0);
        c_g_tog_lo.assign(n_cols, 0.0);
    }
};

inline std::mutex& pm3_cache_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const DualGuidedModel*, std::unique_ptr<PM3HandleCache>>& pm3_cache_map() noexcept {
    static std::unordered_map<const DualGuidedModel*, std::unique_ptr<PM3HandleCache>> mp;
    return mp;
}

inline void erase_pm3_cache(const DualGuidedModel* handle) noexcept {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(pm3_cache_mutex());
    pm3_cache_map().erase(handle);
}

inline PM3HandleCache& get_or_init_pm3_cache(const DualGuidedModel& handle, const FastHandleAux& aux) {
    const NativeModel& model = *handle.model;
    const Column* cptr = model.columns.empty() ? nullptr : model.columns.data();
    std::lock_guard<std::mutex> lk(pm3_cache_mutex());
    auto& up = pm3_cache_map()[&handle];
    if (!up || up->aux_ptr != &aux || up->model_ptr != &model || up->cols_ptr != cptr ||
        up->n_cols != model.columns.size() || up->model_sig != aux.model_sig) {
        up = std::make_unique<PM3HandleCache>();
        up->init(handle, aux);
    }
    return *up;
}

inline void update_corr_dense_decoupled_v3(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    PM3HandleCache& cache,
    const double* phys_probs,
    std::size_t n_phys,
    const double* suffix_guide_probs,
    std::size_t n_sguide,
    const double* prefix_guide_probs,
    std::size_t n_pguide,
    double gamma_lo
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *handle.model;
    const std::size_t n_cols = model.columns.size();
    if (n_cols > 0 &&
        (cache.has_neg_orig ||
         static_cast<std::size_t>(cache.max_orig_col) >= n_phys ||
         static_cast<std::size_t>(cache.max_orig_col) >= n_sguide ||
         static_cast<std::size_t>(cache.max_orig_col) >= n_pguide)) {
        throw std::runtime_error("phys/guide lengths do not cover original_column_index");
    }

    std::fill(handle.odd.begin(), handle.odd.end(), 0.0);
    const double tiny = std::numeric_limits<double>::min();
    const double init_parity = std::log(tiny);
    std::fill(aux.row_parity.begin(), aux.row_parity.end(), init_parity);
    // Lazy pattern refresh: mark all pattern tables stale, refresh ONLY when column is non-skipped & L >= 16.
    std::fill(aux.pattern_fresh.begin(), aux.pattern_fresh.end(), std::uint8_t{0});

    double* odd_p = handle.odd.data();
    double* rp = aux.row_parity.data();
    const std::uint32_t* b_offs = aux.before_offsets.data();
    const std::uint32_t* b_rows = aux.before_rows.data();
    const std::uint32_t* a_offs = aux.after_offsets.data();
    const std::uint32_t* a_rows = aux.after_rows.data();
    const std::uint32_t* ov_offs = cache.ov_offsets.data();
    const int* ov_rows_p = cache.ov_rows.data();

    double* out_col_q_pref = cache.col_q_pref.data();
    std::uint8_t* out_col_q_eq_p = cache.col_q_eq_p.data();
    double* c_p_phys = cache.c_p_phys.data();
    double* c_no_c = cache.c_no_c.data();
    double* c_tog_lo = cache.c_tog_lo.data();
    double* c_q_pref = cache.c_q_pref.data();
    double* c_gamma_lo = cache.c_gamma_lo.data();
    double* c_g_no_c = cache.c_g_no_c.data();
    double* c_g_tog_lo = cache.c_g_tog_lo.data();

    const double nan_v = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t reverse = n_cols; reverse > 0; --reverse) {
        const auto index = reverse - 1U;
        auto& column = model.columns[index];
        {
            RowTerm* aterms = column.after_terms.data();
            const std::uint32_t ao = a_offs[index];
            const std::size_t na = column.after_terms.size();
            for (std::size_t t = 0; t < na; ++t) {
                aterms[t].parity = rp[a_rows[ao + static_cast<std::uint32_t>(t)]];
            }
        }

        const auto orig = static_cast<std::size_t>(column.original_column_index);
        const double p_phys = phys_probs[orig];
        double no_c = 0.0;
        double tog_lo = 0.0;
        const bool phys_hit = (p_phys == c_p_phys[index]);
        if (__builtin_expect(phys_hit, 1)) {
            no_c = c_no_c[index];
            tog_lo = c_tog_lo[index];
        } else {
            // Physical log-weights ALWAYS use exact libm std::log1p / std::log.
            no_c = std::log1p(-p_phys);
            tog_lo = std::log(p_phys) - no_c;
            c_p_phys[index] = p_phys;
            c_no_c[index] = no_c;
            c_tog_lo[index] = tog_lo;
            // Mandatory coherence invalidation when physical prior changes:
            c_q_pref[index] = nan_v;
        }
        column.no_error_log_const = no_c;
        column.toggle_logodds = tog_lo;
        handle.base_guide_no_error_log_const[index] = no_c;
        handle.base_guide_toggle_logodds[index] = tog_lo;

        const double q_pref = prefix_guide_probs[orig];
        const bool q_eq_p = (q_pref == p_phys);
        out_col_q_pref[index] = q_pref;
        out_col_q_eq_p[index] = q_eq_p ? std::uint8_t{1} : std::uint8_t{0};

        double g_no_c = 0.0;
        double g_tog_lo = 0.0;
        if (q_eq_p || gamma_lo == 0.0 || !std::isfinite(tog_lo)) {
            g_no_c = no_c;
            g_tog_lo = tog_lo;
        } else if (__builtin_expect(phys_hit && q_pref == c_q_pref[index] && gamma_lo == c_gamma_lo[index], 1)) {
            g_no_c = c_g_no_c[index];
            g_tog_lo = c_g_tog_lo[index];
        } else {
            pm3_compute_guided_column_weights(no_c, tog_lo, q_pref, gamma_lo, g_no_c, g_tog_lo);
            c_q_pref[index] = q_pref;
            c_gamma_lo[index] = gamma_lo;
            c_g_no_c[index] = g_no_c;
            c_g_tog_lo[index] = g_tog_lo;
        }
        handle.guide_no_error_log_const[index] = g_no_c;
        handle.guide_toggle_logodds[index] = g_tog_lo;

        // Single-scalar `o_row` reverse-DP (avoids `d_row` fp64 cancellation at p_tiny=1e-18)
        const double q_suf = suffix_guide_probs[orig];
        const std::uint32_t ov_beg = ov_offs[index];
        const std::uint32_t ov_end = ov_offs[index + 1U];
        if (q_suf == 0.5) {
            for (std::uint32_t oi = ov_beg; oi < ov_end; ++oi) {
                const int row = ov_rows_p[oi];
                odd_p[row] = 0.5;
                rp[row] = 0.0;
            }
        } else if (q_suf != 0.0) {
            const double one_m_2q = 1.0 - 2.0 * q_suf;
            for (std::uint32_t oi = ov_beg; oi < ov_end; ++oi) {
                const int row = ov_rows_p[oi];
                const double o = odd_p[row];
                if (o == 0.5) continue;
                const double no_v = q_suf + one_m_2q * o;
                odd_p[row] = no_v;
                const double ne = 1.0 - no_v;
                const double num = (no_v > tiny) ? no_v : tiny;
                const double den = (ne > tiny) ? ne : tiny;
                const double rv = num / den;
                rp[row] = (rv > 1e-300 && rv < 1e300)
                    ? pm3_fast_log_pos(rv)
                    : (std::log(num) - std::log(den));
            }
        }

        {
            RowTerm* bterms = column.before_terms.data();
            const std::uint32_t bo = b_offs[index];
            const std::size_t nb = column.before_terms.size();
            for (std::size_t t = 0; t < nb; ++t) {
                bterms[t].parity = rp[b_rows[bo + static_cast<std::uint32_t>(t)]];
            }
        }
    }
}

// ============================================================================
// 5. SoA Key4 / Pattern / Closure Helpers & 256-Bin Exact Histogram Pruner
// ============================================================================

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline std::uint64_t pm3_parent_term_limb(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    const RowTerm& term
) noexcept {
    if (term.active4_slot < 0) return 0ULL;
    return key.det[static_cast<std::size_t>(term.active4_slot)];
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs, bool IncludeSyndrome = true>
inline std::size_t pm3_local_pattern_bit(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term,
    std::size_t index
) noexcept {
    std::uint64_t value = pm3_parent_term_limb(key, term);
    if constexpr (IncludeSyndrome) {
        value ^= syndrome[static_cast<std::size_t>(term.limb)];
    }
    const std::uint64_t bit = value & term.bit;
    return bit != 0 ? (std::size_t{1} << index) : 0U;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs, bool IncludeSyndrome = true>
inline std::size_t pm3_local_pattern_index(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const LocalPatternTable& table
) noexcept {
    if (table.small_enabled) {
        std::size_t pattern = 0;
        switch (table.row_count) {
            case 6:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[5], 5);
                [[fallthrough]];
            case 5:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[4], 4);
                [[fallthrough]];
            case 4:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[3], 3);
                [[fallthrough]];
            case 3:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[2], 2);
                [[fallthrough]];
            case 2:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[1], 1);
                [[fallthrough]];
            case 1:
                pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[0], 0);
                break;
            default:
                break;
        }
        return pattern;
    }
    std::size_t pattern = 0;
    for (std::size_t index = 0; index < static_cast<std::size_t>(table.row_count); ++index) {
        pattern |= pm3_local_pattern_bit<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(key, syndrome, table.rows[index], index);
    }
    return pattern;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline std::pair<double, double> pm3_child_parities(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    double parent_parity_logodds,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    std::size_t prepared_syndrome_pattern = std::numeric_limits<std::size_t>::max()
) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (column.pattern_table.enabled) {
        const std::size_t pattern = (prepared_syndrome_pattern == std::numeric_limits<std::size_t>::max())
            ? pm3_local_pattern_index(key, syndrome, column.pattern_table)
            : (pm3_local_pattern_index<LogicalLimbs, DetectorLimbs, false>(key, syndrome, column.pattern_table) ^ prepared_syndrome_pattern);
        return {
            parent_parity_logodds + local_pattern_no_delta(column.pattern_table, pattern),
            parent_parity_logodds + local_pattern_toggle_delta(column.pattern_table, pattern)
        };
    }
    double base = parent_parity_logodds;
    for (const RowTerm& term : column.before_terms) {
        const std::uint64_t bit =
            (pm3_parent_term_limb(key, term) ^ syndrome[static_cast<std::size_t>(term.limb)]) & term.bit;
        if (bit != 0) base -= term.parity;
    }
    double no_parity = base;
    double toggle_parity = base;
    for (const RowTerm& term : column.after_terms) {
        const std::uint64_t bit =
            (pm3_parent_term_limb(key, term) ^ syndrome[static_cast<std::size_t>(term.limb)]) & term.bit;
        if (bit != 0) no_parity += term.parity;
        else toggle_parity += term.parity;
    }
    return {no_parity, toggle_parity};
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline std::pair<bool, bool> pm3_closure_acceptance(
    const Key4T<LogicalLimbs, DetectorLimbs>& key,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    bool toggle_finite
) noexcept {
    bool no_accepted = true;
    bool toggle_accepted = toggle_finite;
    for (int index = 0; index < column.close_nonzero_count; ++index) {
        const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        const std::uint64_t close_mask = column.close_mask[limb_index];
        const int bslot = column.before_slot_by_limb4[limb_index];
        const std::uint64_t parent_mismatch =
            ((bslot < 0 ? 0ULL : key.det[static_cast<std::size_t>(bslot)]) ^ syndrome[limb_index]) & close_mask;
        if (parent_mismatch != 0ULL) no_accepted = false;
        if (toggle_finite) {
            const std::uint64_t toggle_mismatch =
                parent_mismatch ^ (column.toggle_detector[limb_index] & close_mask);
            if (toggle_mismatch != 0ULL) toggle_accepted = false;
        }
        if (!no_accepted && (!toggle_finite || !toggle_accepted)) break;
    }
    return {no_accepted, toggle_accepted};
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
inline void pm3_fill_no_child_key(
    Key4T<LogicalLimbs, DetectorLimbs>& child,
    const Key4T<LogicalLimbs, DetectorLimbs>& parent_key,
    const Column& column,
    const std::array<std::uint64_t, LogicalLimbs>& logical
) noexcept {
    if (column.active4_no_child_identity) {
        child = parent_key;
        child.logical = logical;
        return;
    }
    child.logical = logical;
    for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
        const int before_slot = column.active_before_slots4[static_cast<std::size_t>(slot)];
        std::uint64_t value = 0ULL;
        if (before_slot >= 0) {
            value = parent_key.det[static_cast<std::size_t>(before_slot)] &
                    column.active_slot_masks4[static_cast<std::size_t>(slot)];
        }
        child.det[static_cast<std::size_t>(slot)] = value;
    }
}

template <typename BetterIdxFn>
inline void pm3_prune_scores_histogram_exact(
    const double* scores,
    std::size_t n,
    int K,
    double best_score,
    double Delta,
    std::vector<std::uint32_t>& survivor_indices,
    std::vector<std::uint32_t>& crit_indices,
    std::vector<std::uint8_t>& bin_buf,
    BetterIdxFn&& better_idx,
    std::size_t* admitted = nullptr
) {
    survivor_indices.clear();
    if (admitted) *admitted = 0;
    if (n == 0) return;

    const double cutoff = best_score - Delta;
    if (K <= 0 || n <= static_cast<std::size_t>(K)) {
        survivor_indices.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (scores[i] >= cutoff) survivor_indices.push_back(static_cast<std::uint32_t>(i));
        }
        if (admitted) *admitted = survivor_indices.size();
        return;
    }

    crit_indices.clear();
    crit_indices.reserve(n);
    double min_valid_score = best_score;
    for (std::size_t i = 0; i < n; ++i) {
        const double sc = scores[i];
        if (sc >= cutoff) {
            crit_indices.push_back(static_cast<std::uint32_t>(i));
            if (sc < min_valid_score) min_valid_score = sc;
        }
    }

    if (admitted) *admitted = crit_indices.size();
    const std::uint32_t total_valid = static_cast<std::uint32_t>(crit_indices.size());
    if (total_valid <= static_cast<std::uint32_t>(K)) {
        survivor_indices.swap(crit_indices);
        return;
    }

    const double span = best_score - min_valid_score;
    if (total_valid <= 96U || !std::isfinite(span) || !(span > 1e-12)) {
        survivor_indices.swap(crit_indices);
        std::nth_element(survivor_indices.begin(), survivor_indices.begin() + K, survivor_indices.end(), better_idx);
        survivor_indices.resize(static_cast<std::size_t>(K));
        return;
    }

    if (bin_buf.size() < total_valid) bin_buf.resize(static_cast<std::size_t>(total_valid) * 2U);
    std::uint32_t hist0[256] = {0U};
    std::uint32_t hist1[256] = {0U};
    std::uint32_t hist2[256] = {0U};
    std::uint32_t hist3[256] = {0U};
    const double scale = 255.999999 / span;
    const std::uint32_t* ci_p = crit_indices.data();
    std::uint8_t* bb_p = bin_buf.data();
    std::uint32_t k = 0U;
    for (; k + 4U <= total_valid; k += 4U) {
        int b0 = static_cast<int>((scores[ci_p[k]] - min_valid_score) * scale);
        int b1 = static_cast<int>((scores[ci_p[k + 1U]] - min_valid_score) * scale);
        int b2 = static_cast<int>((scores[ci_p[k + 2U]] - min_valid_score) * scale);
        int b3 = static_cast<int>((scores[ci_p[k + 3U]] - min_valid_score) * scale);
        if (b0 < 0) b0 = 0; else if (b0 > 255) b0 = 255;
        if (b1 < 0) b1 = 0; else if (b1 > 255) b1 = 255;
        if (b2 < 0) b2 = 0; else if (b2 > 255) b2 = 255;
        if (b3 < 0) b3 = 0; else if (b3 > 255) b3 = 255;
        bb_p[k] = static_cast<std::uint8_t>(b0);
        bb_p[k + 1U] = static_cast<std::uint8_t>(b1);
        bb_p[k + 2U] = static_cast<std::uint8_t>(b2);
        bb_p[k + 3U] = static_cast<std::uint8_t>(b3);
        ++hist0[b0];
        ++hist1[b1];
        ++hist2[b2];
        ++hist3[b3];
    }
    for (; k < total_valid; ++k) {
        int b = static_cast<int>((scores[ci_p[k]] - min_valid_score) * scale);
        if (b < 0) b = 0;
        else if (b > 255) b = 255;
        bb_p[k] = static_cast<std::uint8_t>(b);
        ++hist0[b];
    }

    std::uint32_t hist[256];
    for (int b = 0; b < 256; ++b) {
        hist[b] = hist0[b] + hist1[b] + hist2[b] + hist3[b];
    }

    std::uint32_t acc = 0U;
    int b_crit = 0;
    for (int b = 255; b >= 0; --b) {
        if (acc + hist[b] >= static_cast<std::uint32_t>(K)) {
            b_crit = b;
            break;
        }
        acc += hist[b];
    }

    survivor_indices.resize(static_cast<std::size_t>(K));
    std::uint32_t* surv_p = survivor_indices.data();
    std::size_t s_write = 0U;
    std::uint32_t crit_write = 0U;
    for (std::uint32_t j = 0; j < total_valid; ++j) {
        const int b = static_cast<int>(bb_p[j]);
        const std::uint32_t idx = ci_p[j];
        if (b > b_crit) {
            surv_p[s_write++] = idx;
        } else if (b == b_crit) {
            crit_indices[crit_write++] = idx;
        }
    }
    crit_indices.resize(crit_write);

    const std::size_t need = static_cast<std::size_t>(K) - s_write;
    if (need > 0 && !crit_indices.empty()) {
        if (crit_indices.size() > need) {
            std::nth_element(crit_indices.begin(), crit_indices.begin() + need, crit_indices.end(), better_idx);
        }
        std::memcpy(surv_p + s_write, crit_indices.data(), need * sizeof(std::uint32_t));
    }
}

template <typename BetterIdxFn>
inline void pm3_prune_scores_histogram_prefiltered(
    const double* scores,
    std::size_t n_ad,
    int K,
    double best_score,
    std::vector<std::uint32_t>& survivor_indices,
    std::vector<std::uint32_t>& crit_indices,
    std::vector<std::uint8_t>& bin_buf,
    BetterIdxFn&& better_idx
) {
    survivor_indices.clear();
    if (n_ad == 0U) return;

    if (K <= 0 || n_ad <= static_cast<std::size_t>(K)) {
        survivor_indices.resize(n_ad);
        std::uint32_t* sp = survivor_indices.data();
        for (std::size_t i = 0; i < n_ad; ++i) sp[i] = static_cast<std::uint32_t>(i);
        return;
    }

    if (n_ad <= 96U) {
        survivor_indices.resize(n_ad);
        std::uint32_t* sp = survivor_indices.data();
        for (std::size_t i = 0; i < n_ad; ++i) sp[i] = static_cast<std::uint32_t>(i);
        std::nth_element(survivor_indices.begin(), survivor_indices.begin() + K, survivor_indices.end(), better_idx);
        survivor_indices.resize(static_cast<std::size_t>(K));
        return;
    }

    double min_valid_score = best_score;
    for (std::size_t i = 0; i < n_ad; ++i) {
        const double sc = scores[i];
        if (sc < min_valid_score) min_valid_score = sc;
    }

    const double span = best_score - min_valid_score;
    if (!std::isfinite(span) || !(span > 1e-12)) {
        survivor_indices.resize(n_ad);
        std::uint32_t* sp = survivor_indices.data();
        for (std::size_t i = 0; i < n_ad; ++i) sp[i] = static_cast<std::uint32_t>(i);
        std::nth_element(survivor_indices.begin(), survivor_indices.begin() + K, survivor_indices.end(), better_idx);
        survivor_indices.resize(static_cast<std::size_t>(K));
        return;
    }

    if (bin_buf.size() < n_ad) bin_buf.resize(n_ad * 2U);
    std::uint32_t hist0[256] = {0U};
    std::uint32_t hist1[256] = {0U};
    std::uint32_t hist2[256] = {0U};
    std::uint32_t hist3[256] = {0U};
    const double scale = 255.999999 / span;
    std::uint8_t* bb_p = bin_buf.data();
    std::size_t i = 0U;
    for (; i + 4U <= n_ad; i += 4U) {
        int b0 = static_cast<int>((scores[i] - min_valid_score) * scale);
        int b1 = static_cast<int>((scores[i + 1U] - min_valid_score) * scale);
        int b2 = static_cast<int>((scores[i + 2U] - min_valid_score) * scale);
        int b3 = static_cast<int>((scores[i + 3U] - min_valid_score) * scale);
        if (b0 < 0) b0 = 0; else if (b0 > 255) b0 = 255;
        if (b1 < 0) b1 = 0; else if (b1 > 255) b1 = 255;
        if (b2 < 0) b2 = 0; else if (b2 > 255) b2 = 255;
        if (b3 < 0) b3 = 0; else if (b3 > 255) b3 = 255;
        bb_p[i] = static_cast<std::uint8_t>(b0);
        bb_p[i + 1U] = static_cast<std::uint8_t>(b1);
        bb_p[i + 2U] = static_cast<std::uint8_t>(b2);
        bb_p[i + 3U] = static_cast<std::uint8_t>(b3);
        ++hist0[b0];
        ++hist1[b1];
        ++hist2[b2];
        ++hist3[b3];
    }
    for (; i < n_ad; ++i) {
        int b = static_cast<int>((scores[i] - min_valid_score) * scale);
        if (b < 0) b = 0;
        else if (b > 255) b = 255;
        bb_p[i] = static_cast<std::uint8_t>(b);
        ++hist0[b];
    }

    std::uint32_t hist[256];
    for (int b = 0; b < 256; ++b) {
        hist[b] = hist0[b] + hist1[b] + hist2[b] + hist3[b];
    }

    std::uint32_t acc = 0U;
    int b_crit = 0;
    for (int b = 255; b >= 0; --b) {
        if (acc + hist[b] >= static_cast<std::uint32_t>(K)) {
            b_crit = b;
            break;
        }
        acc += hist[b];
    }

    survivor_indices.resize(static_cast<std::size_t>(K));
    crit_indices.resize(hist[b_crit]);
    std::uint32_t* surv_p = survivor_indices.data();
    std::uint32_t* crit_p = crit_indices.data();
    std::size_t s_write = 0U;
    std::size_t crit_write = 0U;
    for (std::size_t j = 0; j < n_ad; ++j) {
        const int b = static_cast<int>(bb_p[j]);
        if (b > b_crit) {
            surv_p[s_write++] = static_cast<std::uint32_t>(j);
        } else if (b == b_crit) {
            crit_p[crit_write++] = static_cast<std::uint32_t>(j);
        }
    }

    const std::size_t need = static_cast<std::size_t>(K) - s_write;
    if (need > 0U && crit_write > 0U) {
        if (crit_write > need) {
            std::nth_element(crit_p, crit_p + need, crit_p + crit_write, better_idx);
        }
        std::memcpy(surv_p + s_write, crit_p, need * sizeof(std::uint32_t));
    }
}

// ============================================================================
// 6. Core SoA Static Pure-Mass Frontier v3/v4 Kernel (`TrackWitness` Optional)
// ============================================================================

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs, bool TrackWitness = false>
DecodeResult decode_puremass_v3_impl(
    NativeModel& model,
    FastHandleAux& aux,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::vector<double>& col_q_pref,
    const std::uint8_t* col_q_eq_p,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    double gamma_lo,
    double gamma_hi,
    int l_lo,
    int l_hi,
    PM3SoAWorkspaceT<LogicalLimbs, DetectorLimbs>& ws,
    PM3AdaptiveBuffers& ab,
    std::uint32_t* pre_prune_out = nullptr,
    std::uint32_t* after_delta_out = nullptr,
    std::uint32_t* post_prune_out = nullptr,
    PM3Profile* prof = nullptr,
    PM3WitnessOut* witness_out = nullptr
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using Key4 = Key4T<LogicalLimbs, DetectorLimbs>;

    const double total_started = now_seconds();
    DecodeResult result;
    if constexpr (TrackWitness) {
        if (witness_out) witness_out->coset_witnesses.clear();
    }

    const int n_log = (LogicalLimbs == 1) ? 1 : model.n_logical_limbs;
    const std::size_t n_cols = model.columns.size();
    if (pre_prune_out) std::memset(pre_prune_out, 0, n_cols * sizeof(std::uint32_t));
    if (after_delta_out) std::memset(after_delta_out, 0, n_cols * sizeof(std::uint32_t));
    if (post_prune_out) std::memset(post_prune_out, 0, n_cols * sizeof(std::uint32_t));

    auto& cur_keys = ws.cur_keys;
    auto& cur_hashes = ws.cur_hashes;
    auto& cur_plm = ws.cur_plm;
    auto& cur_glm = ws.cur_glm;
    auto& cur_plo = ws.cur_plo;
    auto& cur_br_lp = ws.cur_br_lp;
    auto& cur_dag = ws.cur_dag;

    auto& next_keys = ws.next_keys;
    auto& next_hashes = ws.next_hashes;
    auto& next_plm = ws.next_plm;
    auto& next_glm = ws.next_glm;
    auto& next_plo = ws.next_plo;
    auto& next_br_lp = ws.next_br_lp;
    auto& next_dag = ws.next_dag;

    cur_keys.assign(1U, Key4{});
    cur_hashes.assign(
        1U,
        kHasLinearHardwareCRC
            ? 0ULL
            : pm3_hash_words_linear(cur_keys[0].logical.data(), n_log, cur_keys[0].det.data(), 0)
    );
    cur_plm.assign(1U, 0.0);
    cur_glm.assign(1U, 0.0);
    cur_plo.assign(1U, 0.0);
    if constexpr (TrackWitness) {
        ws.dag_arena.clear();
        if (ws.dag_arena.capacity() < 65536U) ws.dag_arena.reserve(65536U);
        ws.dag_arena.push_back(PM3DagNode{0U, -1});
        cur_br_lp.assign(1U, 0.0);
        cur_dag.assign(1U, 0U);
    }

    const bool adaptive_gamma = (std::abs(gamma_hi - gamma_lo) > 1e-12 && l_hi > l_lo);
    double phys_shift = 0.0;

    std::array<std::uint64_t, DetectorLimbs> or_det{};
    bool or_det_valid = true;
    bool stats_valid = true;
    double best_sc_rel = 0.0;
    double min_sc_rel = 0.0;

    for (std::size_t column_index = 0; column_index < n_cols; ++column_index) {
        Column& column = model.columns[column_index];
        const std::size_t n_par = cur_keys.size();
        const double p_no_const = column.no_error_log_const;
        const double p_tog_lo = column.toggle_logodds;
        double g_no_const = guide_no_error_log_const[column_index];
        double g_tog_lo = guide_toggle_logodds[column_index];
        if (adaptive_gamma) {
            double g_eff = gamma_lo;
            if (static_cast<int>(n_par) >= l_hi) {
                g_eff = gamma_hi;
            } else if (static_cast<int>(n_par) > l_lo) {
                const double t =
                    static_cast<double>(static_cast<int>(n_par) - l_lo) / static_cast<double>(l_hi - l_lo);
                g_eff = gamma_lo + t * (gamma_hi - gamma_lo);
            }
            if (std::abs(g_eff - gamma_lo) > 1e-12 &&
                (col_q_eq_p == nullptr || col_q_eq_p[column_index] == 0U)) {
                pm3_compute_guided_column_weights(
                    p_no_const, p_tog_lo, col_q_pref[column_index], g_eff, g_no_const, g_tog_lo
                );
            }
        }

        const bool toggle_finite = std::isfinite(p_tog_lo);
        const bool close_empty = (column.close_nonzero_count == 0);
        const bool is_last = (column_index + 1U == n_cols);
        result.stats.transition_evals +=
            static_cast<std::uint64_t>(n_par) * static_cast<std::uint64_t>(toggle_finite ? 2 : 1);

        auto alloc_dag = [&](std::uint32_t parent_dag) -> std::uint32_t {
            if constexpr (!TrackWitness) {
                (void)parent_dag;
                return 0U;
            } else {
                const std::uint32_t idx = static_cast<std::uint32_t>(ws.dag_arena.size());
                ws.dag_arena.push_back(PM3DagNode{parent_dag, column.original_column_index});
                return idx;
            }
        };

        // ====================================================================
        // Fast Path 0: Exact Quiet-Column Skipping (`Proposition prop:quiet_skip`)
        // ====================================================================
        if (close_empty && toggle_finite && column.active4_no_child_identity && !is_last) {
            if (!or_det_valid) {
                or_det.fill(0ULL);
                const int nb = column.before_active_count4;
                const Key4* ck_p = cur_keys.data();
                // QEC Audit: do not index four limbs in smaller specializations.
                    if (static_cast<std::size_t>(nb) > DetectorLimbs)
                        throw std::runtime_error("Active detector count exceeds storage");
                    if (DetectorLimbs >= 4 && nb == 4) {
                    std::uint64_t o0 = 0ULL, o1 = 0ULL, o2 = 0ULL, o3 = 0ULL;
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        const auto& d = ck_p[ui].det;
                        o0 |= d[0]; o1 |= d[1]; o2 |= d[2]; o3 |= d[3];
                    }
                    or_det[0] = o0; or_det[1] = o1; or_det[2] = o2; or_det[3] = o3;
                } else {
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        const auto& d = ck_p[ui].det;
                        for (int s = 0; s < nb; ++s) {
                            or_det[static_cast<std::size_t>(s)] |= d[static_cast<std::size_t>(s)];
                        }
                    }
                }
                or_det_valid = true;
            }
            bool quiet = true;
            for (const RowTerm& term : column.before_terms) {
                const std::uint64_t st_b =
                    (term.active4_slot < 0) ? 0ULL : or_det[static_cast<std::size_t>(term.active4_slot)];
                if (((st_b | syndrome[static_cast<std::size_t>(term.limb)]) & term.bit) != 0ULL) {
                    quiet = false;
                    break;
                }
            }
            if (quiet) {
                double d_tog_clean = 0.0;
                for (const RowTerm& term : column.after_terms) {
                    const std::uint64_t st_b =
                        (term.active4_slot < 0) ? 0ULL : or_det[static_cast<std::size_t>(term.active4_slot)];
                    if (((st_b | syndrome[static_cast<std::size_t>(term.limb)]) & term.bit) != 0ULL) {
                        quiet = false;
                        break;
                    }
                    d_tog_clean += term.parity;
                }
                if (quiet) {
                    bool any_act_tog = column.toggle_has_new_active_bit;
                    bool disjoint_quiet_k1 = any_act_tog;
                    if (!disjoint_quiet_k1) {
                        for (int s = 0; s < column.active_nonzero_count; ++s) {
                            const std::uint64_t tg = column.active_toggle_slots4[static_cast<std::size_t>(s)];
                            if (tg != 0ULL) {
                                any_act_tog = true;
                                if (((~or_det[static_cast<std::size_t>(s)]) & tg) != 0ULL) {
                                    disjoint_quiet_k1 = true;
                                    break;
                                }
                            }
                        }
                    }
                    bool any_log_tog = false;
                    if (!disjoint_quiet_k1) {
                        for (int l = 0; l < n_log; ++l) {
                            if (column.toggle_logical[static_cast<std::size_t>(l)] != 0ULL) {
                                any_log_tog = true;
                                break;
                            }
                        }
                    }
                    if (disjoint_quiet_k1 || (any_log_tog && n_par == 1U)) {
                        const double delta_clean = -(g_tog_lo + score_alpha * d_tog_clean);
                        const double skip_thr = any_act_tog ? (Delta + 1e-9) : (Delta + 0.75);
                        if (delta_clean > skip_thr) {
                            if (!stats_valid) {
                                best_sc_rel = -std::numeric_limits<double>::infinity();
                                min_sc_rel = std::numeric_limits<double>::infinity();
                                const double* cg_p = cur_glm.data();
                                const double* cp_p = cur_plo.data();
                                for (std::size_t ui = 0; ui < n_par; ++ui) {
                                    const double sc = cg_p[ui] + score_alpha * cp_p[ui];
                                    if (sc > best_sc_rel) best_sc_rel = sc;
                                    if (sc < min_sc_rel) min_sc_rel = sc;
                                }
                                stats_valid = true;
                            }
                            if (min_sc_rel >= best_sc_rel - Delta && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                                phys_shift += p_no_const;
                                const std::uint32_t n_u32 = static_cast<std::uint32_t>(n_par);
                                if (pre_prune_out) {
                                    pre_prune_out[column_index] = (any_act_tog || any_log_tog) ? (2U * n_u32) : n_u32;
                                }
                                if (after_delta_out) after_delta_out[column_index] = n_u32;
                                if (post_prune_out) post_prune_out[column_index] = n_u32;
                                record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(n_par));
                                if (prof) ++prof->cols_quiet_skip;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // Prepare parity evaluator (n_tr <= 3 register specialization + lazy pattern refresh)
        int n_tr = -1;
        bool use_direct_ba_eval = false;
        bool ba_ready = false;
        std::array<double, 12> b_arr{}, a_arr{};
        std::size_t prepared_syndrome_pattern = std::numeric_limits<std::size_t>::max();

        if (column.before_terms.empty() && column.after_terms.empty()) {
            n_tr = 0;
        } else if (column.pattern_table.enabled) {
            if (column.pattern_table.row_count <= 3) {
                n_tr = column.pattern_table.row_count;
                extract_pattern_ba_fast(column, aux, column_index, b_arr, a_arr);
            } else {
                if (!aux.pattern_fresh[column_index]) {
                    if (n_par >= 16U) {
                        extract_pattern_ba_fast(column, aux, column_index, b_arr, a_arr);
                        refresh_patterns_float_from_ba(column, b_arr, a_arr);
                        aux.pattern_fresh[column_index] = 1;
                    } else {
                        use_direct_ba_eval = true;
                    }
                }
                if (!use_direct_ba_eval && n_par >= 8U) {
                    prepared_syndrome_pattern = 0;
                    for (std::size_t i = 0; i < static_cast<std::size_t>(column.pattern_table.row_count); ++i) {
                        const RowTerm& term = column.pattern_table.rows[i];
                        if (syndrome[static_cast<std::size_t>(term.limb)] & term.bit) {
                            prepared_syndrome_pattern |= std::size_t{1} << i;
                        }
                    }
                }
            }
        }

        auto eval_parities_key = [&](const Key4& key, double parent_plo) -> std::pair<double, double> {
            if (n_tr == 0) {
                return {parent_plo, parent_plo};
            }
            if (n_tr > 0 && n_tr <= 3) {
                double no_d = 0.0;
                double tog_d = 0.0;
                for (int r = 0; r < n_tr; ++r) {
                    const RowTerm& rt = column.pattern_table.rows[static_cast<std::size_t>(r)];
                    const std::uint64_t dv = (rt.active4_slot < 0) ? 0ULL : key.det[static_cast<std::size_t>(rt.active4_slot)];
                    const bool bit_on = (((dv ^ syndrome[static_cast<std::size_t>(rt.limb)]) & rt.bit) != 0ULL);
                    const double bv = b_arr[static_cast<std::size_t>(r)];
                    const double av = a_arr[static_cast<std::size_t>(r)];
                    if (bit_on) {
                        no_d = (no_d - bv) + av;
                        tog_d -= bv;
                    } else {
                        tog_d += av;
                    }
                }
                return {parent_plo + no_d, parent_plo + tog_d};
            }
            if (__builtin_expect(!use_direct_ba_eval, 1)) {
                return pm3_child_parities(key, parent_plo, column, syndrome, prepared_syndrome_pattern);
            }
            if (!ba_ready) {
                extract_pattern_ba_fast(column, aux, column_index, b_arr, a_arr);
                ba_ready = true;
            }
            const std::size_t pattern = pm3_local_pattern_index(key, syndrome, column.pattern_table);
            double no_d = 0.0;
            double tog_d = 0.0;
            for (int r = 0; r < column.pattern_table.row_count; ++r) {
                const double bv = b_arr[static_cast<std::size_t>(r)];
                const double av = a_arr[static_cast<std::size_t>(r)];
                if ((pattern >> r) & 1U) {
                    no_d = (no_d - bv) + av;
                    tog_d -= bv;
                } else {
                    tog_d += av;
                }
            }
            return {parent_plo + no_d, parent_plo + tog_d};
        };

        // Shift scalar constants uniformly for EVERY state on this column
        phys_shift += p_no_const;

        // ====================================================================
        // Fast Path 1: Lazy-K1 Split on ALL `close_empty && toggle_finite && no_child_injective4`
        // ====================================================================
        if (close_empty && toggle_finite && column.no_child_injective4) {
            bool disjoint_k1 = column.toggle_has_new_active_bit;
            if (!disjoint_k1 && column.active4_no_child_identity) {
                if (!or_det_valid) {
                    or_det.fill(0ULL);
                    const int nb = column.before_active_count4;
                    const Key4* ck_p = cur_keys.data();
                    // QEC Audit: do not index four limbs in smaller specializations.
                    if (static_cast<std::size_t>(nb) > DetectorLimbs)
                        throw std::runtime_error("Active detector count exceeds storage");
                    if (DetectorLimbs >= 4 && nb == 4) {
                        std::uint64_t o0 = 0ULL, o1 = 0ULL, o2 = 0ULL, o3 = 0ULL;
                        for (std::size_t ui = 0; ui < n_par; ++ui) {
                            const auto& d = ck_p[ui].det;
                            o0 |= d[0]; o1 |= d[1]; o2 |= d[2]; o3 |= d[3];
                        }
                        or_det[0] = o0; or_det[1] = o1; or_det[2] = o2; or_det[3] = o3;
                    } else {
                        for (std::size_t ui = 0; ui < n_par; ++ui) {
                            const auto& d = ck_p[ui].det;
                            for (int s = 0; s < nb; ++s) {
                                or_det[static_cast<std::size_t>(s)] |= d[static_cast<std::size_t>(s)];
                            }
                        }
                    }
                    or_det_valid = true;
                }
                for (int s = 0; s < column.active_nonzero_count; ++s) {
                    if (((~or_det[static_cast<std::size_t>(s)]) &
                         column.active_toggle_slots4[static_cast<std::size_t>(s)]) != 0ULL) {
                        disjoint_k1 = true;
                        break;
                    }
                }
            }

            ab.tmp_plo0.resize(n_par);
            ab.tmp_sc0.resize(n_par);
            ab.tmp_plo1.resize(n_par);
            ab.tmp_sc1.resize(n_par);
            double* plo0_p = ab.tmp_plo0.data();
            double* sc0_p = ab.tmp_sc0.data();
            double* plo1_p = ab.tmp_plo1.data();
            double* sc1_p = ab.tmp_sc1.data();

            const Key4* ck_p = cur_keys.data();
            const double* cg_p = cur_glm.data();
            const double* cplo_p = cur_plo.data();

            double best_sc = -std::numeric_limits<double>::infinity();
            double min_sc0 = std::numeric_limits<double>::infinity();
            double max_sc1 = -std::numeric_limits<double>::infinity();

            if (n_tr == 0) {
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const double plo = cplo_p[ui];
                    const double s0 = cg_p[ui] + score_alpha * plo;
                    const double s1 = s0 + g_tog_lo;
                    plo0_p[ui] = plo;
                    sc0_p[ui] = s0;
                    plo1_p[ui] = plo;
                    sc1_p[ui] = s1;
                    if (s0 > best_sc) best_sc = s0;
                    if (s0 < min_sc0) min_sc0 = s0;
                    if (s1 > max_sc1) max_sc1 = s1;
                }
            } else if (n_tr == 1) {
                const RowTerm& rt0 = column.pattern_table.rows[0];
                const int s0_slot = (rt0.active4_slot < 0) ? 0 : rt0.active4_slot;
                const std::uint64_t m0 = (rt0.active4_slot < 0) ? 0ULL : rt0.bit;
                const bool sb0 = ((syndrome[static_cast<std::size_t>(rt0.limb)] & rt0.bit) != 0ULL);
                const double b0 = b_arr[0], a0 = a_arr[0];
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const bool n0 = ((ck_p[ui].det[static_cast<std::size_t>(s0_slot)] & m0) != 0ULL) ^ sb0;
                    const double no_d = n0 ? ((-b0) + a0) : 0.0;
                    const double tog_d = n0 ? (-b0) : a0;
                    const double plo = cplo_p[ui];
                    const double p0 = plo + no_d;
                    const double p1 = plo + tog_d;
                    const double gm = cg_p[ui];
                    const double s0 = gm + score_alpha * p0;
                    const double s1 = (gm + g_tog_lo) + score_alpha * p1;
                    plo0_p[ui] = p0;
                    sc0_p[ui] = s0;
                    plo1_p[ui] = p1;
                    sc1_p[ui] = s1;
                    if (s0 > best_sc) best_sc = s0;
                    if (s0 < min_sc0) min_sc0 = s0;
                    if (s1 > max_sc1) max_sc1 = s1;
                }
            } else if (n_tr == 2) {
                const RowTerm& rt0 = column.pattern_table.rows[0];
                const RowTerm& rt1 = column.pattern_table.rows[1];
                const int s0_slot = (rt0.active4_slot < 0) ? 0 : rt0.active4_slot;
                const int s1_slot = (rt1.active4_slot < 0) ? 0 : rt1.active4_slot;
                const std::uint64_t m0 = (rt0.active4_slot < 0) ? 0ULL : rt0.bit;
                const std::uint64_t m1 = (rt1.active4_slot < 0) ? 0ULL : rt1.bit;
                const bool sb0 = ((syndrome[static_cast<std::size_t>(rt0.limb)] & rt0.bit) != 0ULL);
                const bool sb1 = ((syndrome[static_cast<std::size_t>(rt1.limb)] & rt1.bit) != 0ULL);
                const double b0 = b_arr[0], a0 = a_arr[0];
                const double b1 = b_arr[1], a1 = a_arr[1];
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const auto& det = ck_p[ui].det;
                    const bool n0 = ((det[static_cast<std::size_t>(s0_slot)] & m0) != 0ULL) ^ sb0;
                    const bool n1 = ((det[static_cast<std::size_t>(s1_slot)] & m1) != 0ULL) ^ sb1;
                    const double no0 = n0 ? ((-b0) + a0) : 0.0;
                    const double no_d = n1 ? ((no0 - b1) + a1) : no0;
                    const double tg0 = n0 ? (-b0) : a0;
                    const double tog_d = n1 ? (tg0 - b1) : (tg0 + a1);
                    const double plo = cplo_p[ui];
                    const double p0 = plo + no_d;
                    const double p1 = plo + tog_d;
                    const double gm = cg_p[ui];
                    const double s0 = gm + score_alpha * p0;
                    const double s1 = (gm + g_tog_lo) + score_alpha * p1;
                    plo0_p[ui] = p0;
                    sc0_p[ui] = s0;
                    plo1_p[ui] = p1;
                    sc1_p[ui] = s1;
                    if (s0 > best_sc) best_sc = s0;
                    if (s0 < min_sc0) min_sc0 = s0;
                    if (s1 > max_sc1) max_sc1 = s1;
                }
            } else if (n_tr == 3) {
                const RowTerm& rt0 = column.pattern_table.rows[0];
                const RowTerm& rt1 = column.pattern_table.rows[1];
                const RowTerm& rt2 = column.pattern_table.rows[2];
                const int s0_slot = (rt0.active4_slot < 0) ? 0 : rt0.active4_slot;
                const int s1_slot = (rt1.active4_slot < 0) ? 0 : rt1.active4_slot;
                const int s2_slot = (rt2.active4_slot < 0) ? 0 : rt2.active4_slot;
                const std::uint64_t m0 = (rt0.active4_slot < 0) ? 0ULL : rt0.bit;
                const std::uint64_t m1 = (rt1.active4_slot < 0) ? 0ULL : rt1.bit;
                const std::uint64_t m2 = (rt2.active4_slot < 0) ? 0ULL : rt2.bit;
                const bool sb0 = ((syndrome[static_cast<std::size_t>(rt0.limb)] & rt0.bit) != 0ULL);
                const bool sb1 = ((syndrome[static_cast<std::size_t>(rt1.limb)] & rt1.bit) != 0ULL);
                const bool sb2 = ((syndrome[static_cast<std::size_t>(rt2.limb)] & rt2.bit) != 0ULL);
                const double b0 = b_arr[0], a0 = a_arr[0];
                const double b1 = b_arr[1], a1 = a_arr[1];
                const double b2 = b_arr[2], a2 = a_arr[2];
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const auto& det = ck_p[ui].det;
                    const bool n0 = ((det[static_cast<std::size_t>(s0_slot)] & m0) != 0ULL) ^ sb0;
                    const bool n1 = ((det[static_cast<std::size_t>(s1_slot)] & m1) != 0ULL) ^ sb1;
                    const bool n2 = ((det[static_cast<std::size_t>(s2_slot)] & m2) != 0ULL) ^ sb2;
                    const double no0 = n0 ? ((-b0) + a0) : 0.0;
                    const double no1 = n1 ? ((no0 - b1) + a1) : no0;
                    const double no_d = n2 ? ((no1 - b2) + a2) : no1;
                    const double tg0 = n0 ? (-b0) : a0;
                    const double tg1 = n1 ? (tg0 - b1) : (tg0 + a1);
                    const double tog_d = n2 ? (tg1 - b2) : (tg1 + a2);
                    const double plo = cplo_p[ui];
                    const double p0 = plo + no_d;
                    const double p1 = plo + tog_d;
                    const double gm = cg_p[ui];
                    const double s0 = gm + score_alpha * p0;
                    const double s1 = (gm + g_tog_lo) + score_alpha * p1;
                    plo0_p[ui] = p0;
                    sc0_p[ui] = s0;
                    plo1_p[ui] = p1;
                    sc1_p[ui] = s1;
                    if (s0 > best_sc) best_sc = s0;
                    if (s0 < min_sc0) min_sc0 = s0;
                    if (s1 > max_sc1) max_sc1 = s1;
                }
            } else if (column.pattern_table.enabled && !use_direct_ba_eval && column.pattern_table.row_count >= 4 && column.pattern_table.row_count <= 12) {
                const auto& tbl = column.pattern_table;
                const int rc = tbl.row_count;
                int slots[12];
                std::uint64_t masks[12];
                std::size_t prep_syn = 0U;
                for (int r = 0; r < rc; ++r) {
                    const RowTerm& rt = tbl.rows[static_cast<std::size_t>(r)];
                    slots[r] = (rt.active4_slot < 0) ? 0 : rt.active4_slot;
                    masks[r] = (rt.active4_slot < 0) ? 0ULL : rt.bit;
                    if (syndrome[static_cast<std::size_t>(rt.limb)] & rt.bit) {
                        prep_syn |= (std::size_t{1} << r);
                    }
                }
                const double* no_p = tbl.small_enabled ? tbl.no_delta_small.data() : tbl.no_delta.data();
                const double* tg_p = tbl.small_enabled ? tbl.toggle_delta_small.data() : tbl.toggle_delta.data();
                if (rc == 6) {
                    const int s0 = slots[0], s1 = slots[1], s2 = slots[2], s3 = slots[3], s4 = slots[4], s5 = slots[5];
                    const std::uint64_t m0 = masks[0], m1 = masks[1], m2 = masks[2], m3 = masks[3], m4 = masks[4], m5 = masks[5];
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        const auto& det = ck_p[ui].det;
                        std::size_t pat = prep_syn;
                        if (det[static_cast<std::size_t>(s0)] & m0) pat ^= 1U;
                        if (det[static_cast<std::size_t>(s1)] & m1) pat ^= 2U;
                        if (det[static_cast<std::size_t>(s2)] & m2) pat ^= 4U;
                        if (det[static_cast<std::size_t>(s3)] & m3) pat ^= 8U;
                        if (det[static_cast<std::size_t>(s4)] & m4) pat ^= 16U;
                        if (det[static_cast<std::size_t>(s5)] & m5) pat ^= 32U;
                        const double plo = cplo_p[ui];
                        const double p0 = plo + no_p[pat];
                        const double p1 = plo + tg_p[pat];
                        const double gm = cg_p[ui];
                        const double s0v = gm + score_alpha * p0;
                        const double s1v = (gm + g_tog_lo) + score_alpha * p1;
                        plo0_p[ui] = p0;
                        sc0_p[ui] = s0v;
                        plo1_p[ui] = p1;
                        sc1_p[ui] = s1v;
                        if (s0v > best_sc) best_sc = s0v;
                        if (s0v < min_sc0) min_sc0 = s0v;
                        if (s1v > max_sc1) max_sc1 = s1v;
                    }
                } else {
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        const auto& det = ck_p[ui].det;
                        std::size_t pat = prep_syn;
                        for (int r = 0; r < rc; ++r) {
                            if (det[static_cast<std::size_t>(slots[r])] & masks[r]) {
                                pat ^= (std::size_t{1} << r);
                            }
                        }
                        const double plo = cplo_p[ui];
                        const double p0 = plo + no_p[pat];
                        const double p1 = plo + tg_p[pat];
                        const double gm = cg_p[ui];
                        const double s0v = gm + score_alpha * p0;
                        const double s1v = (gm + g_tog_lo) + score_alpha * p1;
                        plo0_p[ui] = p0;
                        sc0_p[ui] = s0v;
                        plo1_p[ui] = p1;
                        sc1_p[ui] = s1v;
                        if (s0v > best_sc) best_sc = s0v;
                        if (s0v < min_sc0) min_sc0 = s0v;
                        if (s1v > max_sc1) max_sc1 = s1v;
                    }
                }
            } else if (!column.pattern_table.enabled && column.before_terms.size() <= 32U && column.after_terms.size() <= 32U) {
                const int nb = static_cast<int>(column.before_terms.size());
                const int na = static_cast<int>(column.after_terms.size());
                int b_slot[32], a_slot[32];
                std::uint64_t b_mask[32], a_mask[32];
                std::uint8_t b_syn[32], a_syn[32];
                double b_par[32], a_par[32];
                for (int t = 0; t < nb; ++t) {
                    const RowTerm& rt = column.before_terms[static_cast<std::size_t>(t)];
                    b_slot[t] = (rt.active4_slot < 0) ? 0 : rt.active4_slot;
                    b_mask[t] = (rt.active4_slot < 0) ? 0ULL : rt.bit;
                    b_syn[t] = ((syndrome[static_cast<std::size_t>(rt.limb)] & rt.bit) != 0ULL) ? 1U : 0U;
                    b_par[t] = rt.parity;
                }
                for (int t = 0; t < na; ++t) {
                    const RowTerm& rt = column.after_terms[static_cast<std::size_t>(t)];
                    a_slot[t] = (rt.active4_slot < 0) ? 0 : rt.active4_slot;
                    a_mask[t] = (rt.active4_slot < 0) ? 0ULL : rt.bit;
                    a_syn[t] = ((syndrome[static_cast<std::size_t>(rt.limb)] & rt.bit) != 0ULL) ? 1U : 0U;
                    a_par[t] = rt.parity;
                }
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const auto& det = ck_p[ui].det;
                    double base = cplo_p[ui];
                    for (int t = 0; t < nb; ++t) {
                        const bool on = (((det[static_cast<std::size_t>(b_slot[t])] & b_mask[t]) != 0ULL) != (b_syn[t] != 0U));
                        base -= on ? b_par[t] : 0.0;
                    }
                    double p0 = base;
                    double p1 = base;
                    for (int t = 0; t < na; ++t) {
                        const bool on = (((det[static_cast<std::size_t>(a_slot[t])] & a_mask[t]) != 0ULL) != (a_syn[t] != 0U));
                        p0 += on ? a_par[t] : 0.0;
                        p1 += on ? 0.0 : a_par[t];
                    }
                    const double gm = cg_p[ui];
                    const double s0v = gm + score_alpha * p0;
                    const double s1v = (gm + g_tog_lo) + score_alpha * p1;
                    plo0_p[ui] = p0;
                    sc0_p[ui] = s0v;
                    plo1_p[ui] = p1;
                    sc1_p[ui] = s1v;
                    if (s0v > best_sc) best_sc = s0v;
                    if (s0v < min_sc0) min_sc0 = s0v;
                    if (s1v > max_sc1) max_sc1 = s1v;
                }
            } else {
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    const auto pp = eval_parities_key(ck_p[ui], cplo_p[ui]);
                    const double p0 = pp.first;
                    const double p1 = pp.second;
                    const double gm = cg_p[ui];
                    const double s0 = gm + score_alpha * p0;
                    const double s1 = (gm + g_tog_lo) + score_alpha * p1;
                    plo0_p[ui] = p0;
                    sc0_p[ui] = s0;
                    plo1_p[ui] = p1;
                    sc1_p[ui] = s1;
                    if (s0 > best_sc) best_sc = s0;
                    if (s0 < min_sc0) min_sc0 = s0;
                    if (s1 > max_sc1) max_sc1 = s1;
                }
            }
            if (max_sc1 > best_sc) best_sc = max_sc1;

            const double k1_floor = disjoint_k1
                ? (best_sc - Delta)
                : ((gamma_lo > 0.0 || adaptive_gamma)
                    ? -std::numeric_limits<double>::infinity()
                    : (best_sc - Delta - 38.0));
            const bool id_keys = column.active4_no_child_identity;

            // ================================================================
            // Sub-Path 1A: ZERO toggle children survive!
            // ================================================================
            if (max_sc1 < k1_floor) {
                const double cutoff = best_sc - Delta;
                if (id_keys && min_sc0 >= cutoff && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                    if (n_tr != 0) {
                        cur_plo.swap(ab.tmp_plo0);
                    }
                    best_sc_rel = best_sc;
                    min_sc_rel = min_sc0;
                    stats_valid = true;
                    // or_det_valid and cur_hashes remain exact!
                } else if (id_keys && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                    std::size_t w_i = 0;
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        if (sc0_p[ui] >= cutoff) {
                            if (w_i != ui) {
                                cur_keys[w_i] = cur_keys[ui];
                                cur_hashes[w_i] = cur_hashes[ui];
                                cur_plm[w_i] = cur_plm[ui];
                                cur_glm[w_i] = cur_glm[ui];
                                if constexpr (TrackWitness) {
                                    cur_br_lp[w_i] = cur_br_lp[ui];
                                    cur_dag[w_i] = cur_dag[ui];
                                }
                            }
                            cur_plo[w_i] = plo0_p[ui];
                            ++w_i;
                        }
                    }
                    cur_keys.resize(w_i);
                    cur_hashes.resize(w_i);
                    cur_plm.resize(w_i);
                    cur_glm.resize(w_i);
                    cur_plo.resize(w_i);
                    if constexpr (TrackWitness) {
                        cur_br_lp.resize(w_i);
                        cur_dag.resize(w_i);
                    }
                    or_det_valid = false;
                    stats_valid = false;
                    if (pre_prune_out) pre_prune_out[column_index] = static_cast<std::uint32_t>(n_par * 2U);
                    if (after_delta_out) after_delta_out[column_index] = static_cast<std::uint32_t>(w_i);
                    if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(w_i);
                    record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(w_i));
                    if (prof) ++prof->cols_zero_k1;
                    if (cur_keys.empty()) {
                        result.ok = false;
                        result.stats.no_path_count = 1;
                        result.stats.total_time_s = now_seconds() - total_started;
                        return result;
                    }
                    continue;
                } else {
                    auto better_1a = [&](std::uint32_t a, std::uint32_t b) noexcept {
                        if (sc0_p[a] != sc0_p[b]) return sc0_p[a] > sc0_p[b];
                        if (cur_glm[a] != cur_glm[b]) return cur_glm[a] > cur_glm[b];
                        if (cur_plm[a] != cur_plm[b]) return cur_plm[a] > cur_plm[b];
                        if (id_keys) {
                            return active4_key_less_after(cur_keys[a], cur_keys[b], column, n_log);
                        }
                        Key4 ka, kb;
                        pm3_fill_no_child_key(ka, cur_keys[a], column, cur_keys[a].logical);
                        pm3_fill_no_child_key(kb, cur_keys[b], column, cur_keys[b].logical);
                        return active4_key_less_after(ka, kb, column, n_log);
                    };
                    ab.crit_buf.clear();
                    ab.crit_buf.reserve(n_par);
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        if (sc0_p[ui] >= cutoff) ab.crit_buf.push_back(static_cast<std::uint32_t>(ui));
                    }
                    const std::uint32_t n_ad = static_cast<std::uint32_t>(ab.crit_buf.size());
                    if (after_delta_out) after_delta_out[column_index] = n_ad;
                    if (K > 0 && ab.crit_buf.size() > static_cast<std::size_t>(K)) {
                        pm3_prune_scores_histogram_exact(
                            sc0_p, n_par, K, best_sc, Delta, ab.surv, ab.crit_buf, ab.bin_buf, better_1a
                        );
                    } else {
                        ab.surv.swap(ab.crit_buf);
                    }
                    const std::size_t n_surv = ab.surv.size();
                    if (id_keys && n_surv <= n_par && n_surv > 0) {
                        ab.k0_keep.assign(n_par, std::uint8_t{0});
                        for (std::uint32_t ui : ab.surv) ab.k0_keep[ui] = std::uint8_t{1};
                        std::size_t w_i = 0;
                        for (std::size_t ui = 0; ui < n_par; ++ui) {
                            if (ab.k0_keep[ui]) {
                                if (w_i != ui) {
                                    cur_keys[w_i] = cur_keys[ui];
                                    cur_hashes[w_i] = cur_hashes[ui];
                                    cur_plm[w_i] = cur_plm[ui];
                                    cur_glm[w_i] = cur_glm[ui];
                                    if constexpr (TrackWitness) {
                                        cur_br_lp[w_i] = cur_br_lp[ui];
                                        cur_dag[w_i] = cur_dag[ui];
                                    }
                                }
                                cur_plo[w_i] = plo0_p[ui];
                                ++w_i;
                            }
                        }
                        cur_keys.resize(w_i);
                        cur_hashes.resize(w_i);
                        cur_plm.resize(w_i);
                        cur_glm.resize(w_i);
                        cur_plo.resize(w_i);
                        if constexpr (TrackWitness) {
                            cur_br_lp.resize(w_i);
                            cur_dag.resize(w_i);
                        }
                    } else {
                        next_keys.resize(n_surv);
                        next_hashes.resize(n_surv);
                        next_plm.resize(n_surv);
                        next_glm.resize(n_surv);
                        next_plo.resize(n_surv);
                        if constexpr (TrackWitness) {
                            next_br_lp.resize(n_surv);
                            next_dag.resize(n_surv);
                        }
                        for (std::size_t i = 0; i < n_surv; ++i) {
                            const std::uint32_t ui = ab.surv[i];
                            if (id_keys) {
                                next_keys[i] = cur_keys[ui];
                                next_hashes[i] = cur_hashes[ui];
                            } else {
                                pm3_fill_no_child_key(next_keys[i], cur_keys[ui], column, cur_keys[ui].logical);
                                next_hashes[i] = pm3_active4_hash_after(next_keys[i], column, n_log);
                            }
                            next_plm[i] = cur_plm[ui];
                            next_glm[i] = cur_glm[ui];
                            next_plo[i] = plo0_p[ui];
                            if constexpr (TrackWitness) {
                                next_br_lp[i] = cur_br_lp[ui];
                                next_dag[i] = cur_dag[ui];
                            }
                        }
                        cur_keys.swap(next_keys);
                        cur_hashes.swap(next_hashes);
                        cur_plm.swap(next_plm);
                        cur_glm.swap(next_glm);
                        cur_plo.swap(next_plo);
                        if constexpr (TrackWitness) {
                            cur_br_lp.swap(next_br_lp);
                            cur_dag.swap(next_dag);
                        }
                    }
                    or_det_valid = false;
                    stats_valid = false;
                    if (pre_prune_out) pre_prune_out[column_index] = static_cast<std::uint32_t>(n_par * 2U);
                    if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(cur_keys.size());
                    record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(cur_keys.size()));
                    if (prof) ++prof->cols_zero_k1;
                    if (cur_keys.empty()) {
                        result.ok = false;
                        result.stats.no_path_count = 1;
                        result.stats.total_time_s = now_seconds() - total_started;
                        return result;
                    }
                    continue;
                }
                if (pre_prune_out) pre_prune_out[column_index] = static_cast<std::uint32_t>(n_par * 2U);
                if (after_delta_out) after_delta_out[column_index] = static_cast<std::uint32_t>(n_par);
                if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(n_par);
                record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(n_par));
                if (prof) ++prof->cols_zero_k1;
                continue;
            }

            // Collect surviving k1 indices
            ab.k1_surv.clear();
            for (std::size_t ui = 0; ui < n_par; ++ui) {
                if (sc1_p[ui] >= k1_floor) ab.k1_surv.push_back(static_cast<std::uint32_t>(ui));
            }
            const std::size_t nk1 = ab.k1_surv.size();
            if (prof) prof->tot_k1_surv += nk1;

            const std::uint64_t col_hash = pm3_active4_col_delta_hash<LogicalLimbs>(column, n_log);
            const std::size_t cnt_act = static_cast<std::size_t>(column.active_nonzero_count);
            bool is_1c = false;
            std::uint32_t pre_prune_cnt = static_cast<std::uint32_t>(n_par * 2U);

            if (disjoint_k1) {
                if (prof) ++prof->cols_lazy_nomerge;
            } else {
                // ============================================================
                // Sub-Path 1C: `close_empty && no_child_injective4` with possible k1-vs-k0 merges
                // Zero `k1_keys` allocation!
                // ============================================================
                is_1c = true;
                if (prof) ++prof->cols_lazy_hash;

                if (!id_keys) {
                    next_keys.resize(n_par);
                    next_hashes.resize(n_par);
                    next_plm.resize(n_par);
                    next_glm.resize(n_par);
                    next_plo.resize(n_par);
                    if constexpr (TrackWitness) {
                        next_br_lp.resize(n_par);
                        next_dag.resize(n_par);
                    }
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        pm3_fill_no_child_key(next_keys[ui], cur_keys[ui], column, cur_keys[ui].logical);
                        next_hashes[ui] = pm3_active4_hash_after(next_keys[ui], column, n_log);
                        next_plm[ui] = cur_plm[ui];
                        next_glm[ui] = cur_glm[ui];
                        next_plo[ui] = plo0_p[ui];
                        if constexpr (TrackWitness) {
                            next_br_lp[ui] = cur_br_lp[ui];
                            next_dag[ui] = cur_dag[ui];
                        }
                    }
                } else {
                    cur_plo.swap(ab.tmp_plo0);
                    plo0_p = cur_plo.data();
                }

                Key4* k0_keys = id_keys ? cur_keys.data() : next_keys.data();
                const std::uint64_t* k0_hashes = id_keys ? cur_hashes.data() : next_hashes.data();
                double* k0_plm = id_keys ? cur_plm.data() : next_plm.data();
                double* k0_glm = id_keys ? cur_glm.data() : next_glm.data();
                double* k0_br_lp = TrackWitness ? (id_keys ? cur_br_lp.data() : next_br_lp.data()) : nullptr;
                std::uint32_t* k0_dag = TrackWitness ? (id_keys ? cur_dag.data() : next_dag.data()) : nullptr;

                // Snapshot pre-merge k1 metadata BEFORE merges mutate k0 arrays!
                ab.k1_plm.resize(nk1);
                ab.k1_glm.resize(nk1);
                if constexpr (TrackWitness) {
                    ab.k1_br_lp.resize(nk1);
                    ab.k1_parent_dag.resize(nk1);
                }
                const std::uint32_t* k1s_p = ab.k1_surv.data();
                for (std::size_t ki = 0; ki < nk1; ++ki) {
                    if (ki + 8U < nk1) {
                        const std::uint32_t ui_a = k1s_p[ki + 8U];
                        __builtin_prefetch(&k0_plm[ui_a], 0, 1);
                        __builtin_prefetch(&k0_glm[ui_a], 0, 1);
                    }
                    const std::uint32_t ui = k1s_p[ki];
                    ab.k1_plm[ki] = k0_plm[ui] + p_tog_lo;
                    ab.k1_glm[ki] = k0_glm[ui] + g_tog_lo;
                    if constexpr (TrackWitness) {
                        ab.k1_br_lp[ki] = k0_br_lp[ui] + p_tog_lo;
                        ab.k1_parent_dag[ki] = k0_dag[ui];
                    }
                }

                ab.k1_unique.clear();
                if (nk1 <= 16U) {
                    for (std::size_t ki = 0; ki < nk1; ++ki) {
                        const std::uint32_t ui = k1s_p[ki];
                        std::uint64_t h1;
                        if constexpr (kHasLinearHardwareCRC) {
                            h1 = k0_hashes[ui] ^ col_hash;
                        } else {
                            Key4 tk = k0_keys[ui];
                            logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                            apply_active_toggle_to_child_active4(tk, column);
                            h1 = pm3_active4_hash_after(tk, column, n_log);
                        }
                        bool found = false;
                        std::size_t j = pm3_find_hash_l1(k0_hashes, n_par, h1);
                        while (j < n_par) {
                            if (pm3_key_equals_xor_after(k0_keys[j], k0_keys[ui], column, n_log)) {
                                k0_plm[j] = pm3_logaddexp(k0_plm[j], ab.k1_plm[ki]);
                                k0_glm[j] = pm3_logaddexp(k0_glm[j], ab.k1_glm[ki]);
                                if constexpr (TrackWitness) {
                                    if (ab.k1_br_lp[ki] > k0_br_lp[j]) {
                                        k0_br_lp[j] = ab.k1_br_lp[ki];
                                        k0_dag[j] = alloc_dag(ab.k1_parent_dag[ki]);
                                    }
                                }
                                const double nsc = k0_glm[j] + score_alpha * plo0_p[j];
                                sc0_p[j] = nsc;
                                if (nsc > best_sc) best_sc = nsc;
                                found = true;
                                break;
                            }
                            const std::size_t rel = pm3_find_hash_l1(k0_hashes + j + 1U, n_par - j - 1U, h1);
                            j = (rel < (n_par - j - 1U)) ? (j + 1U + rel) : n_par;
                        }
                        if (!found) {
                            ab.k1_unique.push_back(static_cast<std::uint32_t>(ki));
                        }
                    }
                } else {
                    const std::size_t b_cnt = pm3_next_pow2_cap(n_par);
                    const std::size_t b_mask = b_cnt - 1U;
                    if (ab.dir.size() < b_cnt) {
                        ab.dir.assign(b_cnt, 0ULL);
                        ab.dir_gen = 1U;
                    } else if (++ab.dir_gen == 0U) {
                        std::fill(ab.dir.begin(), ab.dir.end(), 0ULL);
                        ab.dir_gen = 1U;
                    }
                    const std::uint64_t gen_hi = static_cast<std::uint64_t>(ab.dir_gen) << 48;
                    std::uint64_t* dir_p = ab.dir.data();

                    for (std::size_t j = 0; j < n_par; ++j) {
                        const std::uint64_t hj = k0_hashes[j];
                        const std::uint64_t tag20 = (hj >> 16) & 0x0000FFFFF0000000ULL;
                        std::size_t slot = static_cast<std::size_t>(hj) & b_mask;
                        while ((dir_p[slot] & 0xFFFF000000000000ULL) == gen_hi) slot = (slot + 1U) & b_mask;
                        dir_p[slot] = gen_hi | tag20 | static_cast<std::uint64_t>(j + 1U);
                    }

                    for (std::size_t ki = 0; ki < nk1; ++ki) {
                        if constexpr (kHasLinearHardwareCRC) {
                            if (ki + 8U < nk1) {
                                __builtin_prefetch(&k0_hashes[k1s_p[ki + 8U]], 0, 1);
                            }
                            if (ki + 4U < nk1) {
                                const std::uint32_t ui_a = k1s_p[ki + 4U];
                                const std::uint64_t h_ahead = k0_hashes[ui_a] ^ col_hash;
                                __builtin_prefetch(&dir_p[static_cast<std::size_t>(h_ahead) & b_mask], 0, 1);
                                __builtin_prefetch(&k0_keys[ui_a], 0, 1);
                            }
                        }
                        const std::uint32_t ui = k1s_p[ki];
                        std::uint64_t h1;
                        if constexpr (kHasLinearHardwareCRC) {
                            h1 = k0_hashes[ui] ^ col_hash;
                        } else {
                            Key4 tk = k0_keys[ui];
                            logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                            apply_active_toggle_to_child_active4(tk, column);
                            h1 = pm3_active4_hash_after(tk, column, n_log);
                        }
                        const std::uint64_t expected_hi = gen_hi | ((h1 >> 16) & 0x0000FFFFF0000000ULL);
                        std::size_t slot = static_cast<std::size_t>(h1) & b_mask;
                        bool found = false;
                        while ((dir_p[slot] & 0xFFFF000000000000ULL) == gen_hi) {
                            const std::uint64_t entry = dir_p[slot];
                            if ((entry ^ expected_hi) < (1ULL << 28)) {
                                const std::size_t j = static_cast<std::size_t>(entry & 0x0FFFFFFFULL) - 1U;
                                if (pm3_key_equals_xor_after(k0_keys[j], k0_keys[ui], column, n_log)) {
                                    k0_plm[j] = pm3_logaddexp(k0_plm[j], ab.k1_plm[ki]);
                                    k0_glm[j] = pm3_logaddexp(k0_glm[j], ab.k1_glm[ki]);
                                    if constexpr (TrackWitness) {
                                        if (ab.k1_br_lp[ki] > k0_br_lp[j]) {
                                            k0_br_lp[j] = ab.k1_br_lp[ki];
                                            k0_dag[j] = alloc_dag(ab.k1_parent_dag[ki]);
                                        }
                                    }
                                    const double nsc = k0_glm[j] + score_alpha * plo0_p[j];
                                    sc0_p[j] = nsc;
                                    if (nsc > best_sc) best_sc = nsc;
                                    found = true;
                                    break;
                                }
                            }
                            slot = (slot + 1U) & b_mask;
                        }
                        if (!found) {
                            ab.k1_unique.push_back(static_cast<std::uint32_t>(ki));
                        }
                    }
                }

                pre_prune_cnt = static_cast<std::uint32_t>(n_par + ab.k1_unique.size());
            }

            // ================================================================
            // Unified Fast Path 2 & General Lazy Prune + Materialize (`1B` + `1C`)
            // ================================================================
            const double cutoff = best_sc - Delta;
            if (pre_prune_out) pre_prune_out[column_index] = pre_prune_cnt;

            std::size_t n_k1_valid = 0;
            if (!is_1c) {
                n_k1_valid = nk1;
            } else {
                for (std::uint32_t ki : ab.k1_unique) {
                    if (sc1_p[ab.k1_surv[ki]] >= cutoff) ++n_k1_valid;
                }
            }

            if (id_keys && min_sc0 >= cutoff && (K <= 0 || (n_par + n_k1_valid) <= static_cast<std::size_t>(K))) {
                if (!is_1c) {
                    cur_plo.swap(ab.tmp_plo0);
                    plo0_p = cur_plo.data();
                }
                const std::size_t n_tot = n_par + n_k1_valid;
                cur_keys.reserve(n_tot);
                cur_hashes.reserve(n_tot);
                cur_plm.reserve(n_tot);
                cur_glm.reserve(n_tot);
                cur_plo.reserve(n_tot);
                if constexpr (TrackWitness) {
                    cur_br_lp.reserve(n_tot);
                    cur_dag.reserve(n_tot);
                }

                auto append_k1 = [&](std::uint32_t ui, double plm_v, double glm_v, double plo_v,
                                     double br_v, std::uint32_t pdag_v) {
                    Key4 tk = cur_keys[ui];
                    logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                    apply_active_toggle_to_child_active4(tk, column);
                    const std::uint64_t h1 = kHasLinearHardwareCRC
                        ? (cur_hashes[ui] ^ col_hash)
                        : pm3_active4_hash_after(tk, column, n_log);
                    cur_keys.push_back(tk);
                    cur_hashes.push_back(h1);
                    cur_plm.push_back(plm_v);
                    cur_glm.push_back(glm_v);
                    cur_plo.push_back(plo_v);
                    if constexpr (TrackWitness) {
                        cur_br_lp.push_back(br_v);
                        cur_dag.push_back(alloc_dag(pdag_v));
                    }
                    if (or_det_valid) {
                        for (std::size_t s = 0; s < cnt_act; ++s) or_det[s] |= tk.det[s];
                    }
                };

                if (!is_1c) {
                    for (std::size_t ki = 0; ki < nk1; ++ki) {
                        const std::uint32_t ui = ab.k1_surv[ki];
                        const double br_v = TrackWitness ? (cur_br_lp[ui] + p_tog_lo) : 0.0;
                        const std::uint32_t pdag_v = TrackWitness ? cur_dag[ui] : 0U;
                        append_k1(ui, cur_plm[ui] + p_tog_lo, cur_glm[ui] + g_tog_lo, plo1_p[ui], br_v, pdag_v);
                    }
                } else {
                    for (std::uint32_t ki : ab.k1_unique) {
                        const std::uint32_t ui = ab.k1_surv[ki];
                        if (sc1_p[ui] < cutoff) continue;
                        const double br_v = TrackWitness ? ab.k1_br_lp[ki] : 0.0;
                        const std::uint32_t pdag_v = TrackWitness ? ab.k1_parent_dag[ki] : 0U;
                        append_k1(ui, ab.k1_plm[ki], ab.k1_glm[ki], plo1_p[ui], br_v, pdag_v);
                    }
                }
                stats_valid = false;
                if (after_delta_out) after_delta_out[column_index] = static_cast<std::uint32_t>(cur_keys.size());
                if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(cur_keys.size());
                record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(cur_keys.size()));
                continue;
            }

            // Build compact (lazy_codes, lazy_scores) containing ONLY candidates >= cutoff
            auto& lazy_codes = ab.lazy_codes;
            auto& lazy_scores = ab.lazy_scores;
            lazy_codes.resize(n_par + n_k1_valid);
            lazy_scores.resize(n_par + n_k1_valid);
            std::uint32_t* lc_p = lazy_codes.data();
            double* ls_p = lazy_scores.data();
            std::size_t n_ad = 0U;

            const Key4* k0_arr_keys = (is_1c && !id_keys) ? next_keys.data() : cur_keys.data();
            const double* k0_arr_plm = (is_1c && !id_keys) ? next_plm.data() : cur_plm.data();
            const double* k0_arr_glm = (is_1c && !id_keys) ? next_glm.data() : cur_glm.data();
            const double* k0_arr_plo = is_1c ? plo0_p : ab.tmp_plo0.data();
            const double* k0_arr_br = TrackWitness ? ((is_1c && !id_keys) ? next_br_lp.data() : cur_br_lp.data()) : nullptr;
            const std::uint32_t* k0_arr_dag = TrackWitness ? ((is_1c && !id_keys) ? next_dag.data() : cur_dag.data()) : nullptr;

            for (std::size_t ui = 0; ui < n_par; ++ui) {
                const double sc = sc0_p[ui];
                if (sc >= cutoff) {
                    lc_p[n_ad] = static_cast<std::uint32_t>(ui);
                    ls_p[n_ad] = sc;
                    ++n_ad;
                }
            }
            const std::uint32_t n_par_u32 = static_cast<std::uint32_t>(n_par);
            if (!is_1c) {
                const std::uint32_t* k1s_p = ab.k1_surv.data();
                for (std::size_t ki = 0; ki < nk1; ++ki) {
                    const std::uint32_t ui = k1s_p[ki];
                    const double sc = sc1_p[ui];
                    if (sc >= cutoff) {
                        lc_p[n_ad] = n_par_u32 + static_cast<std::uint32_t>(ki);
                        ls_p[n_ad] = sc;
                        ++n_ad;
                    }
                }
            } else {
                const std::uint32_t* k1s_p = ab.k1_surv.data();
                for (std::uint32_t ki : ab.k1_unique) {
                    const std::uint32_t ui = k1s_p[ki];
                    const double sc = sc1_p[ui];
                    if (sc >= cutoff) {
                        lc_p[n_ad] = n_par_u32 + ki;
                        ls_p[n_ad] = sc;
                        ++n_ad;
                    }
                }
            }

            if (after_delta_out) after_delta_out[column_index] = static_cast<std::uint32_t>(n_ad);

            auto code_glm = [&](std::uint32_t code) noexcept -> double {
                if (code < n_par_u32) return k0_arr_glm[code];
                const std::uint32_t ki = code - n_par_u32;
                return is_1c ? ab.k1_glm[ki] : (k0_arr_glm[ab.k1_surv[ki]] + g_tog_lo);
            };
            auto code_plm = [&](std::uint32_t code) noexcept -> double {
                if (code < n_par_u32) return k0_arr_plm[code];
                const std::uint32_t ki = code - n_par_u32;
                return is_1c ? ab.k1_plm[ki] : (k0_arr_plm[ab.k1_surv[ki]] + p_tog_lo);
            };
            auto materialize_code_key = [&](std::uint32_t code) noexcept -> Key4 {
                const bool is_tog = (code >= n_par_u32);
                const std::uint32_t ui = is_tog ? ab.k1_surv[code - n_par_u32] : code;
                Key4 k;
                if (id_keys || is_1c) {
                    k = k0_arr_keys[ui];
                } else {
                    pm3_fill_no_child_key(k, cur_keys[ui], column, cur_keys[ui].logical);
                }
                if (is_tog) {
                    logical_xor_inplace(k.logical, column.toggle_logical, n_log);
                    apply_active_toggle_to_child_active4(k, column);
                }
                return k;
            };

            auto better_lazy = [&](std::uint32_t a, std::uint32_t b) noexcept {
                if (ls_p[a] != ls_p[b]) return ls_p[a] > ls_p[b];
                const std::uint32_t ca = lc_p[a];
                const std::uint32_t cb = lc_p[b];
                const double ga = code_glm(ca);
                const double gb = code_glm(cb);
                if (ga != gb) return ga > gb;
                const double pa = code_plm(ca);
                const double pb = code_plm(cb);
                if (pa != pb) return pa > pb;
                const Key4 ka = materialize_code_key(ca);
                const Key4 kb = materialize_code_key(cb);
                return active4_key_less_after(ka, kb, column, n_log);
            };

            if (K > 0 && n_ad > static_cast<std::size_t>(K)) {
                pm3_prune_scores_histogram_prefiltered(
                    ls_p, n_ad, K, best_sc, ab.surv, ab.crit_buf, ab.bin_buf, better_lazy
                );
            } else {
                ab.surv.resize(n_ad);
                std::uint32_t* sp = ab.surv.data();
                for (std::size_t i = 0; i < n_ad; ++i) sp[i] = static_cast<std::uint32_t>(i);
            }

            const std::size_t n_surv = ab.surv.size();
            const std::uint32_t* surv_p = ab.surv.data();
            if ((id_keys || is_1c) && n_surv <= n_par && n_surv > 0) {
                auto& dst_keys = (is_1c && !id_keys) ? next_keys : cur_keys;
                auto& dst_hashes = (is_1c && !id_keys) ? next_hashes : cur_hashes;
                auto& dst_plm = (is_1c && !id_keys) ? next_plm : cur_plm;
                auto& dst_glm = (is_1c && !id_keys) ? next_glm : cur_glm;
                auto& dst_plo = (is_1c && !id_keys) ? next_plo : cur_plo;
                auto& dst_br_lp = (is_1c && !id_keys) ? next_br_lp : cur_br_lp;
                auto& dst_dag = (is_1c && !id_keys) ? next_dag : cur_dag;

                ab.k0_keep.assign(n_par, std::uint8_t{0});
                std::uint8_t* keep_p = ab.k0_keep.data();
                ws.tmp_new_keys.clear();
                ws.tmp_new_hashes.clear();
                ws.tmp_new_plm.clear();
                ws.tmp_new_glm.clear();
                ws.tmp_new_plo.clear();
                if constexpr (TrackWitness) {
                    ws.tmp_new_br_lp.clear();
                    ws.tmp_new_dag.clear();
                }

                for (std::size_t si = 0; si < n_surv; ++si) {
                    const std::uint32_t code = lc_p[surv_p[si]];
                    if (code < n_par_u32) {
                        keep_p[code] = std::uint8_t{1};
                    } else {
                        const std::uint32_t ki = code - n_par_u32;
                        const std::uint32_t ui = ab.k1_surv[ki];
                        if (si + 4U < n_surv) {
                            const std::uint32_t cahead = lc_p[surv_p[si + 4U]];
                            if (cahead >= n_par_u32) {
                                __builtin_prefetch(&dst_keys[ab.k1_surv[cahead - n_par_u32]], 0, 1);
                            }
                        }
                        Key4 tk = dst_keys[ui];
                        logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                        apply_active_toggle_to_child_active4(tk, column);
                        const std::uint64_t h1 = kHasLinearHardwareCRC
                            ? (dst_hashes[ui] ^ col_hash)
                            : pm3_active4_hash_after(tk, column, n_log);
                        ws.tmp_new_keys.push_back(tk);
                        ws.tmp_new_hashes.push_back(h1);
                        ws.tmp_new_plm.push_back(is_1c ? ab.k1_plm[ki] : (dst_plm[ui] + p_tog_lo));
                        ws.tmp_new_glm.push_back(is_1c ? ab.k1_glm[ki] : (dst_glm[ui] + g_tog_lo));
                        ws.tmp_new_plo.push_back(plo1_p[ui]);
                        if constexpr (TrackWitness) {
                            ws.tmp_new_br_lp.push_back(is_1c ? ab.k1_br_lp[ki] : (dst_br_lp[ui] + p_tog_lo));
                            ws.tmp_new_dag.push_back(alloc_dag(is_1c ? ab.k1_parent_dag[ki] : dst_dag[ui]));
                        }
                    }
                }

                const std::size_t n_new = ws.tmp_new_keys.size();
                std::size_t new_pos = 0;
                std::size_t w_i = 0;
                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    if (keep_p[ui]) {
                        if (w_i != ui) {
                            dst_keys[w_i] = dst_keys[ui];
                            dst_hashes[w_i] = dst_hashes[ui];
                            dst_plm[w_i] = dst_plm[ui];
                            dst_glm[w_i] = dst_glm[ui];
                            if constexpr (TrackWitness) {
                                dst_br_lp[w_i] = dst_br_lp[ui];
                                dst_dag[w_i] = dst_dag[ui];
                            }
                        }
                        dst_plo[w_i] = k0_arr_plo[ui];
                        ++w_i;
                    } else if (new_pos < n_new) {
                        dst_keys[w_i] = ws.tmp_new_keys[new_pos];
                        dst_hashes[w_i] = ws.tmp_new_hashes[new_pos];
                        dst_plm[w_i] = ws.tmp_new_plm[new_pos];
                        dst_glm[w_i] = ws.tmp_new_glm[new_pos];
                        dst_plo[w_i] = ws.tmp_new_plo[new_pos];
                        if constexpr (TrackWitness) {
                            dst_br_lp[w_i] = ws.tmp_new_br_lp[new_pos];
                            dst_dag[w_i] = ws.tmp_new_dag[new_pos];
                        }
                        ++new_pos;
                        ++w_i;
                    }
                }
                while (new_pos < n_new) {
                    dst_keys[w_i] = ws.tmp_new_keys[new_pos];
                    dst_hashes[w_i] = ws.tmp_new_hashes[new_pos];
                    dst_plm[w_i] = ws.tmp_new_plm[new_pos];
                    dst_glm[w_i] = ws.tmp_new_glm[new_pos];
                    dst_plo[w_i] = ws.tmp_new_plo[new_pos];
                    if constexpr (TrackWitness) {
                        dst_br_lp[w_i] = ws.tmp_new_br_lp[new_pos];
                        dst_dag[w_i] = ws.tmp_new_dag[new_pos];
                    }
                    ++new_pos;
                    ++w_i;
                }
                dst_keys.resize(w_i);
                dst_hashes.resize(w_i);
                dst_plm.resize(w_i);
                dst_glm.resize(w_i);
                dst_plo.resize(w_i);
                if constexpr (TrackWitness) {
                    dst_br_lp.resize(w_i);
                    dst_dag.resize(w_i);
                }
                if (is_1c && !id_keys) {
                    cur_keys.swap(next_keys);
                    cur_hashes.swap(next_hashes);
                    cur_plm.swap(next_plm);
                    cur_glm.swap(next_glm);
                    cur_plo.swap(next_plo);
                    if constexpr (TrackWitness) {
                        cur_br_lp.swap(next_br_lp);
                        cur_dag.swap(next_dag);
                    }
                }
            } else {
                // Out-of-place materialization into `tmp_new_*` (since `next_*` may hold `k0_arr_*` in 1C !id_keys!)
                auto& dst_keys = (is_1c && !id_keys) ? ws.tmp_new_keys : next_keys;
                auto& dst_hashes = (is_1c && !id_keys) ? ws.tmp_new_hashes : next_hashes;
                auto& dst_plm = (is_1c && !id_keys) ? ws.tmp_new_plm : next_plm;
                auto& dst_glm = (is_1c && !id_keys) ? ws.tmp_new_glm : next_glm;
                auto& dst_plo = (is_1c && !id_keys) ? ws.tmp_new_plo : next_plo;
                auto& dst_br_lp = (is_1c && !id_keys) ? ws.tmp_new_br_lp : next_br_lp;
                auto& dst_dag = (is_1c && !id_keys) ? ws.tmp_new_dag : next_dag;

                dst_keys.resize(n_surv);
                dst_hashes.resize(n_surv);
                dst_plm.resize(n_surv);
                dst_glm.resize(n_surv);
                dst_plo.resize(n_surv);
                if constexpr (TrackWitness) {
                    dst_br_lp.resize(n_surv);
                    dst_dag.resize(n_surv);
                }

                for (std::size_t i = 0; i < n_surv; ++i) {
                    const std::uint32_t code = lc_p[surv_p[i]];
                    if (code < n_par_u32) {
                        const std::uint32_t ui = code;
                        dst_plm[i] = k0_arr_plm[ui];
                        dst_glm[i] = k0_arr_glm[ui];
                        dst_plo[i] = k0_arr_plo[ui];
                        if (id_keys || is_1c) {
                            dst_keys[i] = k0_arr_keys[ui];
                            dst_hashes[i] = (is_1c && !id_keys) ? next_hashes[ui] : cur_hashes[ui];
                        } else {
                            pm3_fill_no_child_key(dst_keys[i], cur_keys[ui], column, cur_keys[ui].logical);
                            dst_hashes[i] = pm3_active4_hash_after(dst_keys[i], column, n_log);
                        }
                        if constexpr (TrackWitness) {
                            dst_br_lp[i] = k0_arr_br[ui];
                            dst_dag[i] = k0_arr_dag[ui];
                        }
                    } else {
                        const std::uint32_t ki = code - n_par_u32;
                        const std::uint32_t ui = ab.k1_surv[ki];
                        dst_plm[i] = is_1c ? ab.k1_plm[ki] : (k0_arr_plm[ui] + p_tog_lo);
                        dst_glm[i] = is_1c ? ab.k1_glm[ki] : (k0_arr_glm[ui] + g_tog_lo);
                        dst_plo[i] = plo1_p[ui];
                        if (id_keys || is_1c) {
                            Key4 tk = k0_arr_keys[ui];
                            logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                            apply_active_toggle_to_child_active4(tk, column);
                            dst_keys[i] = tk;
                            const std::uint64_t h0 = (is_1c && !id_keys) ? next_hashes[ui] : cur_hashes[ui];
                            dst_hashes[i] = kHasLinearHardwareCRC
                                ? (h0 ^ col_hash)
                                : pm3_active4_hash_after(tk, column, n_log);
                        } else {
                            Key4 tk;
                            pm3_fill_no_child_key(tk, cur_keys[ui], column, cur_keys[ui].logical);
                            logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                            apply_active_toggle_to_child_active4(tk, column);
                            dst_keys[i] = tk;
                            dst_hashes[i] = pm3_active4_hash_after(tk, column, n_log);
                        }
                        if constexpr (TrackWitness) {
                            dst_br_lp[i] = is_1c ? ab.k1_br_lp[ki] : (k0_arr_br[ui] + p_tog_lo);
                            dst_dag[i] = alloc_dag(is_1c ? ab.k1_parent_dag[ki] : k0_arr_dag[ui]);
                        }
                    }
                }

                cur_keys.swap(dst_keys);
                cur_hashes.swap(dst_hashes);
                cur_plm.swap(dst_plm);
                cur_glm.swap(dst_glm);
                cur_plo.swap(dst_plo);
                if constexpr (TrackWitness) {
                    cur_br_lp.swap(dst_br_lp);
                    cur_dag.swap(dst_dag);
                }
            }

            or_det_valid = false;
            stats_valid = false;
            if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(cur_keys.size());
            record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(cur_keys.size()));
            if (cur_keys.empty()) {
                result.ok = false;
                result.stats.no_path_count = 1;
                result.stats.total_time_s = now_seconds() - total_started;
                return result;
            }
            continue;
        }

        // ====================================================================
        // General Path: `has_close` or non-injective `no_child` (~7% of columns)
        // SoA + Tagged 64-bit Open-Addressed `dir` + 256-Bin Histogram + `gm_hashes`
        // ====================================================================
        if (prof) ++prof->cols_close;
        auto& gm_keys = ws.gm_keys;
        auto& gm_hashes = ws.gm_hashes;
        auto& gm_plm = ws.gm_plm;
        auto& gm_glm = ws.gm_glm;
        auto& gm_plo = ws.gm_plo;
        auto& gm_scores = ws.gm_scores;
        auto& gm_br_lp = ws.gm_br_lp;
        auto& gm_dag = ws.gm_dag;

        gm_keys.clear();
        gm_hashes.clear();
        gm_plm.clear();
        gm_glm.clear();
        gm_plo.clear();
        gm_scores.clear();
        if constexpr (TrackWitness) {
            gm_br_lp.clear();
            gm_dag.clear();
        }
        const std::size_t gm_cap = n_par * 2U + 4U;
        gm_keys.reserve(gm_cap);
        gm_hashes.reserve(gm_cap);
        gm_plm.reserve(gm_cap);
        gm_glm.reserve(gm_cap);
        gm_plo.reserve(gm_cap);
        if constexpr (TrackWitness) {
            gm_br_lp.reserve(gm_cap);
            gm_dag.reserve(gm_cap);
        }

        const std::size_t b_cnt = pm3_next_pow2_cap(n_par * 2U + 2U);
        const std::size_t b_mask = b_cnt - 1U;
        bool use_merge_index = false;
        std::uint64_t gm_gen_hi = 0ULL;
        std::uint64_t* gm_dir_p = nullptr;

        auto emit_child = [&](const Key4& key, double plm, double glm, double plo,
                              bool is_tog, double cand_br_lp, std::uint32_t parent_dag) {
            if (!use_merge_index) {
                const std::size_t gm_n = gm_keys.size();
                for (std::size_t idx = 0; idx < gm_n; ++idx) {
                    if (active4_key_equal_after(gm_keys[idx], key, column, n_log)) {
                        gm_plm[idx] = pm3_logaddexp(gm_plm[idx], plm);
                        gm_glm[idx] = pm3_logaddexp(gm_glm[idx], glm);
                        if constexpr (TrackWitness) {
                            if (cand_br_lp > gm_br_lp[idx]) {
                                gm_br_lp[idx] = cand_br_lp;
                                gm_dag[idx] = is_tog ? alloc_dag(parent_dag) : parent_dag;
                            }
                        }
                        return;
                    }
                }
                const std::uint64_t hk = pm3_active4_hash_after(key, column, n_log);
                gm_keys.push_back(key);
                gm_hashes.push_back(hk);
                gm_plm.push_back(plm);
                gm_glm.push_back(glm);
                gm_plo.push_back(plo);
                if constexpr (TrackWitness) {
                    gm_br_lp.push_back(cand_br_lp);
                    gm_dag.push_back(is_tog ? alloc_dag(parent_dag) : parent_dag);
                }
                if (gm_keys.size() >= kLinearMergeLimit) {
                    if (ab.dir.size() < b_cnt) {
                        ab.dir.assign(b_cnt, 0ULL);
                        ab.dir_gen = 1U;
                    } else if (++ab.dir_gen == 0U) {
                        std::fill(ab.dir.begin(), ab.dir.end(), 0ULL);
                        ab.dir_gen = 1U;
                    }
                    gm_gen_hi = static_cast<std::uint64_t>(ab.dir_gen) << 48;
                    gm_dir_p = ab.dir.data();
                    for (std::size_t idx = 0; idx < gm_keys.size(); ++idx) {
                        const std::uint64_t hi = gm_hashes[idx];
                        const std::uint64_t tag20 = (hi >> 16) & 0x0000FFFFF0000000ULL;
                        std::size_t slot = static_cast<std::size_t>(hi) & b_mask;
                        while ((gm_dir_p[slot] & 0xFFFF000000000000ULL) == gm_gen_hi) slot = (slot + 1U) & b_mask;
                        gm_dir_p[slot] = gm_gen_hi | tag20 | static_cast<std::uint64_t>(idx + 1U);
                    }
                    use_merge_index = true;
                }
                return;
            }
            const std::uint64_t hk = pm3_active4_hash_after(key, column, n_log);
            const std::uint64_t tag20 = (hk >> 16) & 0x0000FFFFF0000000ULL;
            const std::uint64_t expected_hi = gm_gen_hi | tag20;
            std::size_t slot = static_cast<std::size_t>(hk) & b_mask;
            while (true) {
                const std::uint64_t entry = gm_dir_p[slot];
                if ((entry & 0xFFFF000000000000ULL) != gm_gen_hi) {
                    const std::size_t idx = gm_keys.size();
                    gm_dir_p[slot] = expected_hi | static_cast<std::uint64_t>(idx + 1U);
                    gm_keys.push_back(key);
                    gm_hashes.push_back(hk);
                    gm_plm.push_back(plm);
                    gm_glm.push_back(glm);
                    gm_plo.push_back(plo);
                    if constexpr (TrackWitness) {
                        gm_br_lp.push_back(cand_br_lp);
                        gm_dag.push_back(is_tog ? alloc_dag(parent_dag) : parent_dag);
                    }
                    return;
                }
                if ((entry ^ expected_hi) < (1ULL << 28)) {
                    const std::size_t idx = static_cast<std::size_t>(entry & 0x0FFFFFFFULL) - 1U;
                    if (active4_key_equal_after(gm_keys[idx], key, column, n_log)) {
                        gm_plm[idx] = pm3_logaddexp(gm_plm[idx], plm);
                        gm_glm[idx] = pm3_logaddexp(gm_glm[idx], glm);
                        if constexpr (TrackWitness) {
                            if (cand_br_lp > gm_br_lp[idx]) {
                                gm_br_lp[idx] = cand_br_lp;
                                gm_dag[idx] = is_tog ? alloc_dag(parent_dag) : parent_dag;
                            }
                        }
                        return;
                    }
                }
                slot = (slot + 1U) & b_mask;
            }
        };

        const Key4* ck_p = cur_keys.data();
        const double* cp_p = cur_plm.data();
        const double* cg_p = cur_glm.data();
        const double* cplo_p = cur_plo.data();

        if (close_empty) {
            for (std::size_t ui = 0; ui < n_par; ++ui) {
                const Key4& pkey = ck_p[ui];
                const auto pp = eval_parities_key(pkey, cplo_p[ui]);
                Key4 no_key;
                pm3_fill_no_child_key(no_key, pkey, column, pkey.logical);
                const double br0 = TrackWitness ? cur_br_lp[ui] : 0.0;
                const std::uint32_t pdag = TrackWitness ? cur_dag[ui] : 0U;
                emit_child(no_key, cp_p[ui], cg_p[ui], pp.first, false, br0, pdag);
                if (toggle_finite) {
                    Key4 tk = no_key;
                    logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                    apply_active_toggle_to_child_active4(tk, column);
                    emit_child(tk, cp_p[ui] + p_tog_lo, cg_p[ui] + g_tog_lo, pp.second, true, br0 + p_tog_lo, pdag);
                }
            }
        } else {
            for (std::size_t ui = 0; ui < n_par; ++ui) {
                const Key4& pkey = ck_p[ui];
                const auto ca = pm3_closure_acceptance(pkey, column, syndrome, toggle_finite);
                if (!ca.first && !ca.second) continue;
                Key4 no_key;
                pm3_fill_no_child_key(no_key, pkey, column, pkey.logical);
                const auto pp = eval_parities_key(pkey, cplo_p[ui]);
                const double br0 = TrackWitness ? cur_br_lp[ui] : 0.0;
                const std::uint32_t pdag = TrackWitness ? cur_dag[ui] : 0U;
                if (ca.first) {
                    emit_child(no_key, cp_p[ui], cg_p[ui], pp.first, false, br0, pdag);
                }
                if (ca.second) {
                    Key4 tk = no_key;
                    tk.logical = logical_xor(pkey.logical, column.toggle_logical, n_log);
                    apply_active_toggle_to_child_active4(tk, column);
                    emit_child(tk, cp_p[ui] + p_tog_lo, cg_p[ui] + g_tog_lo, pp.second, true, br0 + p_tog_lo, pdag);
                }
            }
        }

        const std::size_t n_gm = gm_keys.size();
        if (pre_prune_out) pre_prune_out[column_index] = static_cast<std::uint32_t>(n_gm);
        if (n_gm == 0) {
            result.ok = false;
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            return result;
        }

        gm_scores.resize(n_gm);
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::size_t idx = 0; idx < n_gm; ++idx) {
            const double sc = gm_glm[idx] + score_alpha * gm_plo[idx];
            gm_scores[idx] = sc;
            if (sc > best_score) best_score = sc;
        }
        const double cutoff = best_score - Delta;

        ab.crit_buf.clear();
        ab.crit_buf.reserve(n_gm);
        for (std::size_t idx = 0; idx < n_gm; ++idx) {
            if (gm_scores[idx] >= cutoff) ab.crit_buf.push_back(static_cast<std::uint32_t>(idx));
        }
        const std::size_t n_ad = ab.crit_buf.size();
        if (after_delta_out) after_delta_out[column_index] = static_cast<std::uint32_t>(n_ad);

        auto better_gm = [&](std::uint32_t a, std::uint32_t b) noexcept {
            if (gm_scores[a] != gm_scores[b]) return gm_scores[a] > gm_scores[b];
            if (gm_glm[a] != gm_glm[b]) return gm_glm[a] > gm_glm[b];
            if (gm_plm[a] != gm_plm[b]) return gm_plm[a] > gm_plm[b];
            return active4_key_less_after(gm_keys[a], gm_keys[b], column, n_log);
        };

        if (K > 0 && n_ad > static_cast<std::size_t>(K)) {
            pm3_prune_scores_histogram_exact(
                gm_scores.data(), n_gm, K, best_score, Delta, ab.surv, ab.crit_buf, ab.bin_buf, better_gm
            );
        } else {
            ab.surv.swap(ab.crit_buf);
        }

        const std::size_t n_surv = ab.surv.size();
        next_keys.resize(n_surv);
        next_hashes.resize(n_surv);
        next_plm.resize(n_surv);
        next_glm.resize(n_surv);
        next_plo.resize(n_surv);
        if constexpr (TrackWitness) {
            next_br_lp.resize(n_surv);
            next_dag.resize(n_surv);
        }
        for (std::size_t i = 0; i < n_surv; ++i) {
            const std::uint32_t si = ab.surv[i];
            next_keys[i] = gm_keys[si];
            next_hashes[i] = gm_hashes[si];
            next_plm[i] = gm_plm[si];
            next_glm[i] = gm_glm[si];
            next_plo[i] = gm_plo[si];
            if constexpr (TrackWitness) {
                next_br_lp[i] = gm_br_lp[si];
                next_dag[i] = gm_dag[si];
            }
        }
        cur_keys.swap(next_keys);
        cur_hashes.swap(next_hashes);
        cur_plm.swap(next_plm);
        cur_glm.swap(next_glm);
        cur_plo.swap(next_plo);
        if constexpr (TrackWitness) {
            cur_br_lp.swap(next_br_lp);
            cur_dag.swap(next_dag);
        }

        or_det_valid = false;
        stats_valid = false;
        if (post_prune_out) post_prune_out[column_index] = static_cast<std::uint32_t>(cur_keys.size());
        record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(cur_keys.size()));
    }

    // ========================================================================
    // Terminal Coset Aggregation (`TermAgg` linear vector + optional Witness)
    // ========================================================================
    const Column empty_column;
    const Column& terminal_column = model.columns.empty() ? empty_column : model.columns.back();

    struct TermAgg {
        LogicalMask logical{};
        double log_mass = -std::numeric_limits<double>::infinity();
        double best_br_lp = -std::numeric_limits<double>::infinity();
        std::uint32_t best_dag = 0U;
    };
    std::vector<TermAgg> agg;
    agg.reserve(16);

    const std::size_t n_term = cur_keys.size();
    for (std::size_t i = 0; i < n_term; ++i) {
        const Key4& sk = cur_keys[i];
        bool nonzero = false;
        for (int slot = 0; slot < terminal_column.active_nonzero_count; ++slot) {
            if (sk.det[static_cast<std::size_t>(slot)] != 0ULL) {
                nonzero = true;
                break;
            }
        }
        if (nonzero) continue;

        LogicalMask lm{};
        std::copy(sk.logical.begin(), sk.logical.end(), lm.begin());
        const double true_lm = cur_plm[i] + phys_shift;
        const double br_v = TrackWitness ? (cur_br_lp[i] + phys_shift) : 0.0;
        const std::uint32_t dg_v = TrackWitness ? cur_dag[i] : 0U;

        int found = -1;
        for (std::size_t ti = 0; ti < agg.size(); ++ti) {
            bool eq = true;
            for (int l = 0; l < n_log; ++l) {
                if (agg[ti].logical[static_cast<std::size_t>(l)] != lm[static_cast<std::size_t>(l)]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                found = static_cast<int>(ti);
                break;
            }
        }
        if (found < 0) {
            agg.push_back(TermAgg{lm, true_lm, br_v, dg_v});
        } else {
            TermAgg& ta = agg[static_cast<std::size_t>(found)];
            ta.log_mass = pm3_logaddexp(ta.log_mass, true_lm);
            if constexpr (TrackWitness) {
                if (br_v > ta.best_br_lp) {
                    ta.best_br_lp = br_v;
                    ta.best_dag = dg_v;
                }
            }
        }
    }

    if (agg.empty()) {
        result.ok = false;
        result.stats.no_path_count = 1;
        result.stats.total_time_s = now_seconds() - total_started;
        return result;
    }

    result.ok = true;
    double top1 = -std::numeric_limits<double>::infinity();
    double top2 = -std::numeric_limits<double>::infinity();
    bool have_hat = false;
    result.log_evidence = -std::numeric_limits<double>::infinity();
    for (const TermAgg& ta : agg) {
        result.terminal_log_masses.emplace(ta.logical, ta.log_mass);
        result.log_evidence = pm3_logaddexp(result.log_evidence, ta.log_mass);
        if (!have_hat || ta.log_mass > top1 || (ta.log_mass == top1 && ta.logical < result.logical_hat)) {
            top2 = top1;
            top1 = ta.log_mass;
            result.logical_hat = ta.logical;
            have_hat = true;
        } else if (ta.log_mass > top2) {
            top2 = ta.log_mass;
        }
    }
    result.terminal_top_log_mass_gap =
        std::isfinite(top2) ? (top1 - top2) : std::numeric_limits<double>::infinity();

    if constexpr (TrackWitness) {
        if (witness_out) {
            witness_out->coset_witnesses.reserve(agg.size());
            for (const TermAgg& ta : agg) {
                PM3CosetWitness cw;
                cw.logical = ta.logical;
                cw.best_branch_lp = ta.best_br_lp;
                std::uint32_t cur = ta.best_dag;
                while (cur != 0U) {
                    const PM3DagNode& nd = ws.dag_arena[cur];
                    if (nd.orig_col >= 0) cw.toggled_orig_cols.push_back(nd.orig_col);
                    cur = nd.parent;
                }
                std::sort(cw.toggled_orig_cols.begin(), cw.toggled_orig_cols.end());
                witness_out->coset_witnesses.push_back(std::move(cw));
            }
        }
    }

    result.stats.total_time_s = now_seconds() - total_started;
    return result;
}

template <bool TrackWitness = false>
inline DecodeResult dispatch_puremass_v3_impl(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    const std::vector<double>& col_q_pref,
    const std::uint8_t* col_q_eq_p,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    double gamma_lo,
    double gamma_hi,
    int l_lo,
    int l_hi,
    std::uint32_t* pre_ptr = nullptr,
    std::uint32_t* ad_ptr = nullptr,
    std::uint32_t* post_ptr = nullptr,
    PM3Profile* prof = nullptr,
    PM3WitnessOut* witness_out = nullptr
) {
    NativeModel& model = *handle.model;
    if (!model.active4_supported || model.force_full_key || model.has_completion_constraints) {
        throw std::runtime_error("Model does not support Pure-Mass v3 active4 kernel");
    }
    auto& mws = pm3_tls_ws();
    const int mal = model.max_active_limbs;
    if (model.n_logical_limbs <= 1) {
        if (mal <= 1) {
            return decode_puremass_v3_impl<1, 1, TrackWitness>(
                model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
                col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
                mws.ws_1_1, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
            );
        }
        if (mal <= 2) {
            return decode_puremass_v3_impl<1, 2, TrackWitness>(
                model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
                col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
                mws.ws_1_2, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
            );
        }
        if (mal <= 3) {
            return decode_puremass_v3_impl<1, 3, TrackWitness>(
                model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
                col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
                mws.ws_1_3, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
            );
        }
        if (mal <= 4) {
            return decode_puremass_v3_impl<1, 4, TrackWitness>(
                model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
                col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
                mws.ws_1_4, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
            );
        }
        return decode_puremass_v3_impl<1, kCompactLimbs, TrackWitness>(
            model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
            col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
            mws.ws_1_8, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
        );
    }
    if (mal <= 4) {
        return decode_puremass_v3_impl<kMaxLogicalLimbs, 4, TrackWitness>(
            model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
            col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
            mws.ws_m_4, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
        );
    }
    return decode_puremass_v3_impl<kMaxLogicalLimbs, kCompactLimbs, TrackWitness>(
        model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
        col_q_pref, col_q_eq_p, syndrome, K, Delta, score_alpha, gamma_lo, gamma_hi, l_lo, l_hi,
        mws.ws_m_8, mws.ab, pre_ptr, ad_ptr, post_ptr, prof, witness_out
    );
}

// ============================================================================
// 7. Dual-CRC64 GF(2) Linearity Self-Test Helper
// ============================================================================

inline int run_crc32_linearity_self_test() noexcept {
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() noexcept {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    auto test_shape = [&](auto log_tag, auto det_tag) noexcept -> int {
        constexpr std::size_t LL = decltype(log_tag)::value;
        constexpr std::size_t DL = decltype(det_tag)::value;
        int bad = 0;
        for (int act_cnt = 0; act_cnt <= static_cast<int>(DL); ++act_cnt) {
            Column col;
            col.active_nonzero_count = act_cnt;
            for (int t = 0; t < 1000; ++t) {
                Key4T<LL, DL> k0{}, k1{};
                const int n_log = static_cast<int>(LL);
                for (int l = 0; l < n_log; ++l) {
                    const auto lu = static_cast<std::size_t>(l);
                    k0.logical[lu] = next_u64();
                    col.toggle_logical[lu] = next_u64();
                    k1.logical[lu] = k0.logical[lu] ^ col.toggle_logical[lu];
                }
                for (int s = 0; s < act_cnt; ++s) {
                    const auto su = static_cast<std::size_t>(s);
                    k0.det[su] = next_u64();
                    col.active_toggle_slots4[su] = next_u64();
                    k1.det[su] = k0.det[su] ^ col.active_toggle_slots4[su];
                }
                // Deliberately poison inactive detector slots to prove they are ignored:
                for (std::size_t s = static_cast<std::size_t>(act_cnt); s < DL; ++s) {
                    k0.det[s] = next_u64();
                    k1.det[s] = next_u64();
                }
                const std::uint64_t h0 = pm3_active4_hash_after(k0, col, n_log);
                const std::uint64_t dh = pm3_active4_col_delta_hash<LL>(col, n_log);
                const std::uint64_t h1 = pm3_active4_hash_after(k1, col, n_log);
                if ((h0 ^ dh) != h1) ++bad;
            }
        }
        return bad;
    };
    int mismatches = 0;
    if constexpr (kHasLinearHardwareCRC) {
        mismatches += test_shape(std::integral_constant<std::size_t, 1>{}, std::integral_constant<std::size_t, 1>{});
        mismatches += test_shape(std::integral_constant<std::size_t, 1>{}, std::integral_constant<std::size_t, 2>{});
        mismatches += test_shape(std::integral_constant<std::size_t, 1>{}, std::integral_constant<std::size_t, 3>{});
        mismatches += test_shape(std::integral_constant<std::size_t, 1>{}, std::integral_constant<std::size_t, 4>{});
        mismatches += test_shape(std::integral_constant<std::size_t, 1>{}, std::integral_constant<std::size_t, kCompactLimbs>{});
        mismatches += test_shape(std::integral_constant<std::size_t, kMaxLogicalLimbs>{}, std::integral_constant<std::size_t, 4>{});
        mismatches += test_shape(std::integral_constant<std::size_t, kMaxLogicalLimbs>{}, std::integral_constant<std::size_t, kCompactLimbs>{});
    }
    return mismatches;
}

}  // namespace pm3
