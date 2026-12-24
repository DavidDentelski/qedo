// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
#pragma once
// Modified 2026-12-24 for QEDO. Shared mass arithmetic, key operations,
// workspaces and pruning for the guided sweep in guided_v2_core.hpp.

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

// ============================================================================
// 2. Dual-CRC64 GF(2)-Linear Hashing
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

// ============================================================================
// 4. SoA Key4 / Pattern / Closure Helpers & 256-Bin Exact Histogram Pruner
// ============================================================================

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

}  // namespace pm3
