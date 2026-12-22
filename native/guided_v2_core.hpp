// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
#pragma once
// ============================================================================
// guided_v2_core.hpp
//
// Standalone, thread-safe C++17 engine for Guided Frontier (`v2.0.1`):
//   1. Stage 0 (`stage0_minimal_screen`): deterministic check-serial 1-Way NMS
//      screen (`D_B -> D_A`, residual-damped `B -> A`, unconditioned fallback
//      when `damp_b <= 0.0`, optional true-marginal mode when `use_comp == 0`).
//   2. Stage 1 (`condition_minimal`): deterministic true-marginal (`mode=0`),
//      1-Way (`mode=1`), or single-exchange E2W (`mode=2`) Sum-Product sector
//      conditioning + exact coordinate complementation `(p_A, s_A) -> (p_1, s_1, off)`.
//      Properly preserves `pa_sb0` on `sb == 0`, avoids wasted `gA` sweeps on
//      `m_B == 0` or `sa == 0`, and supports arbitrary `k <= 1024` observables.
//   3. Stage 2+3 (`decode_minimal_frontier`): deterministic 24-sweep damped
//      Sum-Product cavity extraction (`rho = 0.85`), `B = 1` or `B = 4` Kikuchi
//      block lookahead clipped to the exact Theorem 1' box `[p_{1,j}, 1 - p_{1,j}]`,
//      pure physical prefix mass `M_t` (read-only `NativeModel`, zero global UAF
//      caches, explicit `active4_supported` bounds checks), and abstain-only
//      `Fwd + Rev` widening merged via exact `max_lb` on `Z_ell(s)`.
//
// Assumes `_correlated_xz_frontier_native.cpp` and `puremass_v3_core.hpp` have
// already been included in the enclosing translation unit.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "witness_paths.hpp"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define GF_V2_NEON 1
#else
#define GF_V2_NEON 0
#endif

namespace gf_v2 {

inline double now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline double clamp_prob_safe(double p, double lo = 1e-15, double hi = 1.0 - 1e-15) noexcept {
    if (!(p == p)) return lo;
    if (p < lo) return lo;
    if (p > hi) return hi;
    return p;
}

inline double max_phys_prob() noexcept {
    return std::nextafter(1.0, 0.0);
}

inline double parity_combine_step(double odd, bool& flip, double u) noexcept {
    double ps = u;
    if (ps > 0.5) {
        ps = 1.0 - ps;
        flip = !flip;
    }
    if (ps < 0.0) ps = 0.0;
    return odd + (1.0 - 2.0 * odd) * ps;
}

inline double parity_combine_oriented_step(double odd, bool& flip, double u_small, bool u_flip) noexcept {
    if (u_flip) flip = !flip;
    double ps = u_small;
    if (ps < 0.0) ps = 0.0;
    if (ps > 0.5) ps = 0.5;
    return odd + (1.0 - 2.0 * odd) * ps;
}

inline void oriented_mix(
    double q0, double q1,
    double s0, bool f0,
    double s1, bool f1,
    double& out_small, bool& out_flip
) noexcept {
    if (f0 == f1) {
        out_small = q0 * s0 + q1 * s1;
        out_flip = f0;
    } else {
        const double p1_val = q0 * (f0 ? (1.0 - s0) : s0) + q1 * (f1 ? (1.0 - s1) : s1);
        const double p0_val = q0 * (f0 ? s0 : (1.0 - s0)) + q1 * (f1 ? s1 : (1.0 - s1));
        if (p1_val > p0_val) {
            out_small = p0_val;
            out_flip = true;
        } else {
            out_small = p1_val;
            out_flip = false;
        }
    }
    if (out_small < 0.0) out_small = 0.0;
    if (out_small > 0.5) out_small = 0.5;
}

inline double parity_combine_finish(double odd, bool flip) noexcept {
    const double p = flip ? (1.0 - odd) : odd;
    return clamp_prob_safe(p, 1e-300, max_phys_prob());
}

inline double clamp_p64(double p) noexcept {
    if (p < 1e-12) return 1e-12;
    if (p > 1.0 - 1e-12) return 1.0 - 1e-12;
    return p;
}

inline double sigmoid_x64(double x) noexcept {
    if (x > 30.0) x = 30.0;
    if (x < -30.0) x = -30.0;
    if (x >= 0.0) {
        const double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(x);
    return z / (1.0 + z);
}

inline std::array<std::uint64_t, kMaxLimbs> parse_syndrome_bytes(const unsigned char* bytes, int num_detectors) {
    std::array<std::uint64_t, kMaxLimbs> out{};
    const int lim = std::min(num_detectors, kMaxLimbs * 64);
    for (int r = 0; r < lim; ++r) {
        if (bytes[r]) {
            out[static_cast<std::size_t>(r >> 6)] |= (1ULL << (r & 63));
        }
    }
    return out;
}

inline float fast_exp_neg_f32(float ax) noexcept {
    if (ax >= 20.0f) return 0.0f;
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2Hi  = 0.693145751953125f;
    constexpr float kLn2Lo  = 1.428606765330187e-6f;
    const float z = -ax * kInvLn2;
    const int k = static_cast<int>(z - 0.5f);
    const float kf = static_cast<float>(k);
    const float r = (-ax - kf * kLn2Hi) - kf * kLn2Lo;
    float p = 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const std::int32_t exp_bits = (k + 127) << 23;
    float scale;
    std::memcpy(&scale, &exp_bits, sizeof(float));
    return p * scale;
}

inline float fast_log_f32(float y) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &y, sizeof(float));
    int e = static_cast<int>((bits >> 23) & 0xFFU) - 127;
    std::uint32_t m_bits = (bits & 0x007FFFFFU) | 0x3F800000U;
    float m;
    std::memcpy(&m, &m_bits, sizeof(float));
    if (m > 1.4142135623730951f) { m *= 0.5f; ++e; }
    const float t = (m - 1.0f) / (m + 1.0f);
    const float t2 = t * t;
    float poly = (1.0f / 7.0f) * t2 + (1.0f / 5.0f);
    poly = poly * t2 + (1.0f / 3.0f);
    poly = poly * t2 + 1.0f;
    return static_cast<float>(e) * 0.6931471805599453f + 2.0f * t * poly;
}

inline float fast_tanh_half_f32(float x) noexcept {
    const float ax = std::abs(x);
    if (ax >= 17.0f) return (x >= 0.0f) ? (1.0f - 1e-7f) : -(1.0f - 1e-7f);
    const float em = fast_exp_neg_f32(ax);
    const float th = (1.0f - em) / (1.0f + em);
    return (x >= 0.0f) ? th : -th;
}

inline float fast_2atanh_f32(float t) noexcept {
    const float at = std::abs(t);
    if (at >= 1.0f - 3e-7f) return (t >= 0.0f) ? 15.0f : -15.0f;
    return (t >= 0.0f) ? fast_log_f32((1.0f + at) / (1.0f - at)) : -fast_log_f32((1.0f + at) / (1.0f - at));
}

#if GF_V2_NEON
inline float32x4_t fast_log_x4(float32x4_t y) noexcept {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32x4_t bits = vreinterpretq_u32_f32(y);
    int32x4_t e = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(bits, 23)), vdupq_n_s32(127));
    float32x4_t m = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x007FFFFFU)), vdupq_n_u32(0x3F800000U)));
    const uint32x4_t gt = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vsubq_s32(e, vreinterpretq_s32_u32(gt));
    const float32x4_t u = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    const float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t poly = vdupq_n_f32(1.0f / 7.0f);
    poly = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), poly, u2);
    poly = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), poly, u2);
    poly = vfmaq_f32(one, poly, u2);
    return vfmaq_f32(vmulq_f32(vcvtq_f32_s32(e), vdupq_n_f32(0.6931471805599453f)), vmulq_f32(vdupq_n_f32(2.0f), u), poly);
}

inline float32x4_t fast_tanh_half_x4(float32x4_t x) noexcept {
    const uint32x4_t sgn_mask = vdupq_n_u32(0x80000000U);
    const uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(x), sgn_mask);
    const float32x4_t ax = vminq_f32(vabsq_f32(x), vdupq_n_f32(17.0f));
    const float32x4_t neg_ax = vnegq_f32(ax);
    const float32x4_t z = vmulq_f32(neg_ax, vdupq_n_f32(1.4426950408889634f));
    const int32x4_t k = vcvtmq_s32_f32(vaddq_f32(z, vdupq_n_f32(0.5f)));
    const float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vmlsq_f32(neg_ax, kf, vdupq_n_f32(0.693145751953125f));
    r = vmlsq_f32(r, kf, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    const float32x4_t em = vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t th = vminq_f32(vdivq_f32(vsubq_f32(one, em), vaddq_f32(one, em)), vdupq_n_f32(1.0f - 1e-7f));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(th), sgn));
}

inline float32x4_t fast_2atanh_x4(float32x4_t t) noexcept {
    const uint32x4_t sgn_mask = vdupq_n_u32(0x80000000U);
    const uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(t), sgn_mask);
    const float32x4_t at = vminq_f32(vabsq_f32(t), vdupq_n_f32(1.0f - 3e-7f));
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t y = vdivq_f32(vaddq_f32(one, at), vsubq_f32(one, at));
    const float32x4_t lv = vminq_f32(fast_log_x4(y), vdupq_n_f32(15.0f));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(lv), sgn));
}

inline void neon_convolve16(float32x4_t& p0, float32x4_t& p1, float32x4_t& p2, float32x4_t& p3, float omq, float q, std::uint8_t msk) noexcept {
    auto perm4 = [](float32x4_t x, std::uint8_t lo2) noexcept -> float32x4_t {
        if (lo2 == 0U) return x;
        if (lo2 == 1U) return vrev64q_f32(x);
        if (lo2 == 2U) return vextq_f32(x, x, 2);
        return vrev64q_f32(vextq_f32(x, x, 2));
    };
    const std::uint8_t lo2 = msk & 3U, hi2 = (msk >> 2) & 3U;
    float32x4_t a0 = perm4(p0, lo2), a1 = perm4(p1, lo2), a2 = perm4(p2, lo2), a3 = perm4(p3, lo2);
    float32x4_t x0, x1, x2, x3;
    if (hi2 == 0U)      { x0 = a0; x1 = a1; x2 = a2; x3 = a3; }
    else if (hi2 == 1U) { x0 = a1; x1 = a0; x2 = a3; x3 = a2; }
    else if (hi2 == 2U) { x0 = a2; x1 = a3; x2 = a0; x3 = a1; }
    else                { x0 = a3; x1 = a2; x2 = a1; x3 = a0; }
    const float32x4_t vomq = vdupq_n_f32(omq), vq = vdupq_n_f32(q);
    p0 = vfmaq_f32(vmulq_f32(vomq, p0), vq, x0); p1 = vfmaq_f32(vmulq_f32(vomq, p1), vq, x1);
    p2 = vfmaq_f32(vmulq_f32(vomq, p2), vq, x2); p3 = vfmaq_f32(vmulq_f32(vomq, p3), vq, x3);
}

inline void neon_store_log16(float* dst, float32x4_t p0, float32x4_t p1, float32x4_t p2, float32x4_t p3, std::uint64_t reach) noexcept {
    const float32x4_t vminp = vdupq_n_f32(1e-35f);
    const float32x4_t l0 = fast_log_x4(vmaxq_f32(p0, vminp)), l1 = fast_log_x4(vmaxq_f32(p1, vminp));
    const float32x4_t l2 = fast_log_x4(vmaxq_f32(p2, vminp)), l3 = fast_log_x4(vmaxq_f32(p3, vminp));
    if (__builtin_expect((reach & 0xFFFFULL) == 0xFFFFULL, 1)) {
        vst1q_f32(dst + 0, l0); vst1q_f32(dst + 4, l1); vst1q_f32(dst + 8, l2); vst1q_f32(dst + 12, l3);
    } else {
        const float32x4_t vneg = vdupq_n_f32(-690.7755f);
        auto mask4 = [](std::uint64_t m) noexcept -> uint32x4_t {
            const uint32_t a[4] = {(m&1ULL)?0xFFFFFFFFU:0U,(m&2ULL)?0xFFFFFFFFU:0U,(m&4ULL)?0xFFFFFFFFU:0U,(m&8ULL)?0xFFFFFFFFU:0U};
            return vld1q_u32(a);
        };
        vst1q_f32(dst+0, vbslq_f32(mask4(reach>>0), l0, vneg)); vst1q_f32(dst+4, vbslq_f32(mask4(reach>>4), l1, vneg));
        vst1q_f32(dst+8, vbslq_f32(mask4(reach>>8), l2, vneg)); vst1q_f32(dst+12, vbslq_f32(mask4(reach>>12), l3, vneg));
    }
}
#endif

// ============================================================================
// 1. Kikuchi Block Plan (Self-Contained, Zero Global Static Caches)
// ============================================================================

struct KikuchiBlkOcc {
    int col_idx = 0;
    int orig_col = 0;
    std::uint8_t tog_mask = 0;
    std::uint8_t n_edges = 0;
    std::array<int, 4> bp_edges{};
};

struct KikuchiColTouch {
    int blk_id = 0;
    int occ_idx = 0;
    int table_off = 0;
    int logp_off = 0;
    std::uint8_t n_bits = 1;
    std::uint8_t tog_mask = 0;
    std::uint8_t n_open = 0;
    std::uint8_t n_unopen = 0;
    std::array<std::int8_t, 4> open_slot{};
    std::array<std::uint8_t, 4> open_shift{};
    std::array<std::uint8_t, 4> open_pos{};
    std::array<int, 4> open_row{};
    std::array<std::uint8_t, 4> unopen_pos{};
    std::array<int, 4> unopen_row{};
};

struct KikuchiPlan {
    int n_dets = 0;
    int n_cols = 0;
    int n_orig = 0;
    int n_blocks = 0;
    int total_occ = 0;
    int total_tables = 0;
    int total_logp_entries = 0;

    std::vector<int> blk_size;
    std::vector<std::array<int, 4>> blk_rows;
    std::vector<int> blk_occ_off;
    std::vector<KikuchiBlkOcc> occs;
    std::vector<int> blk_table_base;
    std::vector<int> blk_logp_base;

    std::vector<int> col_touch_off;
    std::vector<KikuchiColTouch> col_touches;
    std::vector<int> col_orig;

    // Embedded per-block 1-hop check neighborhood (eliminates static global cache UAF)
    std::vector<int> blk_nbr_off;
    std::vector<int> blk_nbr_rows;
};

struct KikuchiPlanRemap {
    std::vector<int> dst_to_src;
};

constexpr const char* kKikuchiPlanCapName = "GFV2KikuchiPlan";
constexpr const char* kKikuchiRemapCapName = "GFV2KikuchiRemap";

inline void destroy_kikuchi_plan(PyObject* cap) {
    delete static_cast<KikuchiPlan*>(PyCapsule_GetPointer(cap, kKikuchiPlanCapName));
}
inline KikuchiPlan* kikuchi_plan_from_capsule(PyObject* cap) {
    auto* p = static_cast<KikuchiPlan*>(PyCapsule_GetPointer(cap, kKikuchiPlanCapName));
    if (!p) throw std::invalid_argument("Invalid KikuchiPlan capsule");
    return p;
}
inline void destroy_kikuchi_remap(PyObject* cap) {
    delete static_cast<KikuchiPlanRemap*>(PyCapsule_GetPointer(cap, kKikuchiRemapCapName));
}
inline KikuchiPlanRemap* kikuchi_remap_from_capsule(PyObject* cap) {
    auto* p = static_cast<KikuchiPlanRemap*>(PyCapsule_GetPointer(cap, kKikuchiRemapCapName));
    if (!p) throw std::invalid_argument("Invalid KikuchiPlanRemap capsule");
    return p;
}

// Modified 2026-12-17 to report the expanded limit.
inline void validate_compact_model(const NativeModel& model) {
    if (!model.active4_supported || model.force_full_key || model.has_completion_constraints ||
        model.max_active_limbs > kCompactLimbs) {
        throw std::invalid_argument(
            "Active detector frontier exceeds compact 12-limb (768-bit) native limit; "
            "reduce rounds or supply a lower-bandwidth column ordering.");
    }
}

inline std::unique_ptr<KikuchiPlan> build_kikuchi_plan(
    const NativeModel& model,
    const FastBP* bp,
    const std::vector<std::vector<int>>& blocks_in
) {
    validate_compact_model(model);
    const int m = model.num_detectors;
    const int n = static_cast<int>(model.columns.size());
    const int n_orig = bp ? bp->n : n;

    std::vector<std::vector<int>> blocks;
    blocks.reserve(blocks_in.size() + 64);
    std::vector<std::uint8_t> covered(static_cast<std::size_t>(m), 0U);
    for (const auto& blk : blocks_in) {
        if (blk.empty()) continue;
        if (blk.size() > 4U) throw std::invalid_argument("Kikuchi block size exceeds 4");
        std::vector<int> clean;
        for (int r : blk) {
            if (r < 0 || r >= m) throw std::invalid_argument("Kikuchi block row out of range");
            if (std::find(clean.begin(), clean.end(), r) == clean.end()) {
                clean.push_back(r);
                covered[static_cast<std::size_t>(r)] = 1U;
            }
        }
        if (!clean.empty()) blocks.push_back(std::move(clean));
    }
    for (int r = 0; r < m; ++r) {
        if (!covered[static_cast<std::size_t>(r)]) blocks.push_back(std::vector<int>{r});
    }

    const int n_blk = static_cast<int>(blocks.size());
    auto plan = std::make_unique<KikuchiPlan>();
    plan->n_dets = m;
    plan->n_cols = n;
    plan->n_orig = n_orig;
    plan->n_blocks = n_blk;
    plan->blk_size.assign(static_cast<std::size_t>(n_blk), 0);
    plan->blk_rows.assign(static_cast<std::size_t>(n_blk), std::array<int, 4>{-1, -1, -1, -1});

    std::vector<std::vector<std::pair<int, std::uint8_t>>> row_to_blks(static_cast<std::size_t>(m));
    for (int b = 0; b < n_blk; ++b) {
        const auto& br = blocks[static_cast<std::size_t>(b)];
        plan->blk_size[static_cast<std::size_t>(b)] = static_cast<int>(br.size());
        for (std::size_t u = 0; u < br.size(); ++u) {
            const int r = br[u];
            plan->blk_rows[static_cast<std::size_t>(b)][u] = r;
            row_to_blks[static_cast<std::size_t>(r)].emplace_back(b, static_cast<std::uint8_t>(u));
        }
    }

    std::vector<int> first_col(static_cast<std::size_t>(m), n);
    std::vector<int> last_col(static_cast<std::size_t>(m), -1);
    std::vector<std::vector<int>> col_rows(static_cast<std::size_t>(n));
    plan->col_orig.resize(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t) {
        const Column& col = model.columns[static_cast<std::size_t>(t)];
        plan->col_orig[static_cast<std::size_t>(t)] = col.original_column_index;
        for (int lm = 0; lm < model.n_limbs; ++lm) {
            std::uint64_t w = col.toggle_detector[static_cast<std::size_t>(lm)];
            while (w) {
                const int bit = __builtin_ctzll(w);
                w &= (w - 1ULL);
                const int r = (lm << 6) | bit;
                if (r < m) {
                    col_rows[static_cast<std::size_t>(t)].push_back(r);
                    if (t < first_col[static_cast<std::size_t>(r)]) first_col[static_cast<std::size_t>(r)] = t;
                    if (t > last_col[static_cast<std::size_t>(r)]) last_col[static_cast<std::size_t>(r)] = t;
                }
            }
        }
    }

    auto find_bp_edge = [&](int r, int orig) -> int {
        if (!bp || r < 0 || r >= bp->m) return -1;
        const int s = bp->starts[static_cast<std::size_t>(r)];
        const int e = bp->starts[static_cast<std::size_t>(r + 1)];
        for (int k = s; k < e; ++k) {
            if (bp->columns[static_cast<std::size_t>(k)] == orig) return k;
        }
        return -1;
    };

    std::vector<std::vector<KikuchiBlkOcc>> blk_occs(static_cast<std::size_t>(n_blk));
    struct TmpTouch { int b; int k; std::uint8_t mask; };
    std::vector<std::vector<TmpTouch>> tmp_touches(static_cast<std::size_t>(n));
    std::vector<int> blk_seen_col(static_cast<std::size_t>(n_blk), -1);
    std::vector<int> blk_tmp_pos(static_cast<std::size_t>(n_blk), -1);

    for (int t = 0; t < n; ++t) {
        const int orig = plan->col_orig[static_cast<std::size_t>(t)];
        for (int r : col_rows[static_cast<std::size_t>(t)]) {
            const int bp_e = find_bp_edge(r, orig);
            for (const auto& pr : row_to_blks[static_cast<std::size_t>(r)]) {
                const int b = pr.first;
                const std::uint8_t bitm = static_cast<std::uint8_t>(1U << pr.second);
                if (blk_seen_col[static_cast<std::size_t>(b)] != t) {
                    blk_seen_col[static_cast<std::size_t>(b)] = t;
                    const int k = static_cast<int>(blk_occs[static_cast<std::size_t>(b)].size());
                    blk_tmp_pos[static_cast<std::size_t>(b)] = static_cast<int>(tmp_touches[static_cast<std::size_t>(t)].size());
                    KikuchiBlkOcc bo;
                    bo.col_idx = t;
                    bo.orig_col = orig;
                    bo.tog_mask = bitm;
                    bo.n_edges = 0;
                    if (bp_e >= 0) bo.bp_edges[bo.n_edges++] = bp_e;
                    blk_occs[static_cast<std::size_t>(b)].push_back(bo);
                    tmp_touches[static_cast<std::size_t>(t)].push_back(TmpTouch{b, k, bitm});
                } else {
                    KikuchiBlkOcc& bo = blk_occs[static_cast<std::size_t>(b)].back();
                    bo.tog_mask |= bitm;
                    if (bp_e >= 0 && bo.n_edges < 4) bo.bp_edges[bo.n_edges++] = bp_e;
                    tmp_touches[static_cast<std::size_t>(t)][static_cast<std::size_t>(blk_tmp_pos[static_cast<std::size_t>(b)])].mask |= bitm;
                }
            }
        }
    }

    plan->blk_occ_off.resize(static_cast<std::size_t>(n_blk + 1), 0);
    plan->blk_table_base.resize(static_cast<std::size_t>(n_blk), 0);
    plan->blk_logp_base.resize(static_cast<std::size_t>(n_blk), 0);
    int off = 0, tbase = 0, lbase = 0;
    for (int b = 0; b < n_blk; ++b) {
        plan->blk_occ_off[static_cast<std::size_t>(b)] = off;
        plan->blk_table_base[static_cast<std::size_t>(b)] = tbase;
        plan->blk_logp_base[static_cast<std::size_t>(b)] = lbase;
        for (const auto& bo : blk_occs[static_cast<std::size_t>(b)]) plan->occs.push_back(bo);
        const int lb = static_cast<int>(blk_occs[static_cast<std::size_t>(b)].size());
        const int sb = 1 << plan->blk_size[static_cast<std::size_t>(b)];
        off += lb;
        tbase += (lb + 1);
        lbase += (lb + 1) * sb;
    }
    plan->blk_occ_off[static_cast<std::size_t>(n_blk)] = off;
    plan->total_occ = off;
    plan->total_tables = tbase;
    plan->total_logp_entries = lbase;

    plan->col_touch_off.resize(static_cast<std::size_t>(n + 1), 0);
    for (int t = 0; t < n; ++t) {
        plan->col_touch_off[static_cast<std::size_t>(t)] = static_cast<int>(plan->col_touches.size());
        const Column& col = model.columns[static_cast<std::size_t>(t)];
        for (const auto& tt : tmp_touches[static_cast<std::size_t>(t)]) {
            KikuchiColTouch ct;
            ct.blk_id = tt.b;
            ct.occ_idx = tt.k;
            ct.table_off = plan->blk_table_base[static_cast<std::size_t>(tt.b)] + tt.k;
            ct.n_bits = static_cast<std::uint8_t>(plan->blk_size[static_cast<std::size_t>(tt.b)]);
            ct.logp_off = plan->blk_logp_base[static_cast<std::size_t>(tt.b)] + tt.k * (1 << ct.n_bits);
            ct.tog_mask = tt.mask;
            ct.n_open = 0;
            ct.n_unopen = 0;
            for (int u = 0; u < static_cast<int>(ct.n_bits); ++u) {
                const int r = plan->blk_rows[static_cast<std::size_t>(tt.b)][static_cast<std::size_t>(u)];
                if (first_col[static_cast<std::size_t>(r)] < t && t <= last_col[static_cast<std::size_t>(r)]) {
                    const int lm = r >> 6;
                    const int slot = col.before_slot_by_limb4[static_cast<std::size_t>(lm)];
                    if (slot < 0) {
                        throw std::runtime_error("KikuchiPlan internal error: open row has negative before_slot");
                    }
                    const int oi = ct.n_open++;
                    ct.open_slot[static_cast<std::size_t>(oi)] = static_cast<std::int8_t>(slot);
                    ct.open_shift[static_cast<std::size_t>(oi)] = static_cast<std::uint8_t>(r & 63);
                    ct.open_pos[static_cast<std::size_t>(oi)] = static_cast<std::uint8_t>(u);
                    ct.open_row[static_cast<std::size_t>(oi)] = r;
                } else if (t <= first_col[static_cast<std::size_t>(r)]) {
                    const int ui = ct.n_unopen++;
                    ct.unopen_pos[static_cast<std::size_t>(ui)] = static_cast<std::uint8_t>(u);
                    ct.unopen_row[static_cast<std::size_t>(ui)] = r;
                }
            }
            plan->col_touches.push_back(ct);
        }
    }
    plan->col_touch_off[static_cast<std::size_t>(n)] = static_cast<int>(plan->col_touches.size());

    // Precompute per-block 1-hop check neighborhood once at plan construction
    plan->blk_nbr_off.assign(static_cast<std::size_t>(n_blk + 1), 0);
    plan->blk_nbr_rows.clear();
    if (bp && bp->m > 0) {
        std::vector<std::uint32_t> row_stamp(static_cast<std::size_t>(bp->m), 0U);
        std::uint32_t cur_st = 1U;
        std::vector<int> tmp;
        for (int b = 0; b < n_blk; ++b) {
            plan->blk_nbr_off[static_cast<std::size_t>(b)] = static_cast<int>(plan->blk_nbr_rows.size());
            ++cur_st;
            tmp.clear();
            for (int u = 0; u < plan->blk_size[static_cast<std::size_t>(b)]; ++u) {
                const int r = plan->blk_rows[static_cast<std::size_t>(b)][static_cast<std::size_t>(u)];
                if (r >= 0 && r < bp->m && row_stamp[static_cast<std::size_t>(r)] != cur_st) {
                    row_stamp[static_cast<std::size_t>(r)] = cur_st;
                    tmp.push_back(r);
                }
            }
            const int ob = plan->blk_occ_off[static_cast<std::size_t>(b)];
            const int oe = plan->blk_occ_off[static_cast<std::size_t>(b + 1)];
            for (int oi = ob; oi < oe; ++oi) {
                const int col = plan->occs[static_cast<std::size_t>(oi)].orig_col;
                if (col < 0 || col >= bp->n) continue;
                for (int k = bp->cstarts[static_cast<std::size_t>(col)]; k < bp->cstarts[static_cast<std::size_t>(col + 1)]; ++k) {
                    const int r = bp->col_rows[static_cast<std::size_t>(k)];
                    if (row_stamp[static_cast<std::size_t>(r)] != cur_st) {
                        row_stamp[static_cast<std::size_t>(r)] = cur_st;
                        tmp.push_back(r);
                    }
                }
            }
            std::sort(tmp.begin(), tmp.end());
            plan->blk_nbr_rows.insert(plan->blk_nbr_rows.end(), tmp.begin(), tmp.end());
        }
        plan->blk_nbr_off[static_cast<std::size_t>(n_blk)] = static_cast<int>(plan->blk_nbr_rows.size());
    }

    return plan;
}

inline std::unique_ptr<KikuchiPlanRemap> build_kikuchi_remap(
    const KikuchiPlan& src_plan,
    const KikuchiPlan& dst_plan
) {
    auto rm = std::make_unique<KikuchiPlanRemap>();
    rm->dst_to_src.assign(static_cast<std::size_t>(std::max(0, dst_plan.total_occ)), -1);
    std::unordered_map<int, int> col_to_oi;
    const int n_blk_common = std::min(src_plan.n_blocks, dst_plan.n_blocks);
    for (int b = 0; b < n_blk_common; ++b) {
        col_to_oi.clear();
        for (int oi = src_plan.blk_occ_off[static_cast<std::size_t>(b)];
             oi < src_plan.blk_occ_off[static_cast<std::size_t>(b + 1)]; ++oi) {
            col_to_oi[src_plan.occs[static_cast<std::size_t>(oi)].orig_col] = oi;
        }
        for (int oi = dst_plan.blk_occ_off[static_cast<std::size_t>(b)];
             oi < dst_plan.blk_occ_off[static_cast<std::size_t>(b + 1)]; ++oi) {
            auto jt = col_to_oi.find(dst_plan.occs[static_cast<std::size_t>(oi)].orig_col);
            if (jt != col_to_oi.end()) rm->dst_to_src[static_cast<std::size_t>(oi)] = jt->second;
        }
    }
    return rm;
}

inline void apply_kikuchi_remap(
    const KikuchiPlanRemap& rm,
    const std::vector<float>& src_cav,
    std::vector<float>& dst_cav
) {
    const std::size_t n_occ = rm.dst_to_src.size();
    dst_cav.resize(n_occ);
    const int src_sz = static_cast<int>(src_cav.size());
    const int* mp = rm.dst_to_src.data();
    const float* sp = src_cav.data();
    float* dp = dst_cav.data();
    for (std::size_t i = 0; i < n_occ; ++i) {
        const int si = mp[i];
        dp[i] = (si >= 0 && si < src_sz) ? sp[si] : 0.0f;
    }
}

// ============================================================================
// 2. Stage 0 & Stage 1: Check-Serial NMS Screen + E2W / 1W / Marginal Engine
// ============================================================================

struct SimpleBPGraph32 {
    int m = 0, n = 0, nnz = 0;
    std::vector<int32_t> row_ptr, row_var, col_ptr, col_row;
    std::vector<float> L0_split;
    std::vector<double> priors_raw;
    std::vector<double> priors_small;
    std::vector<uint8_t> priors_flip;
    std::vector<uint64_t> obs_limbs;  // flat [n * n_log_limbs]
    int n_log_limbs = 1;

    std::vector<float> L0, post, best_post, c2v, tanh_buf, pref, suff, v_row, prod_buf;
    std::vector<uint8_t> flip, s_eff, hard, row_res;

    void init_from_csc(
        int m_, int n_, const int32_t* csc_indptr, const int32_t* csc_indices,
        const double* priors, const uint64_t* obs_flat, int n_limbs,
        const double* priors_small_in = nullptr, const uint8_t* priors_flip_in = nullptr
    ) {
        m = m_; n = n_; nnz = (n > 0) ? csc_indptr[n] : 0; n_log_limbs = n_limbs;
        col_ptr.assign(csc_indptr, csc_indptr + n + 1);
        col_row.assign(csc_indices, csc_indices + nnz);
        row_ptr.assign(static_cast<std::size_t>(m + 1), 0);
        for (int e = 0; e < nnz; ++e) row_ptr[static_cast<std::size_t>(col_row[e]) + 1]++;
        for (int r = 0; r < m; ++r) row_ptr[static_cast<std::size_t>(r + 1)] += row_ptr[static_cast<std::size_t>(r)];
        row_var.resize(static_cast<std::size_t>(nnz));
        std::vector<int32_t> cur = row_ptr;
        for (int j = 0; j < n; ++j) {
            for (int ce = col_ptr[j]; ce < col_ptr[j + 1]; ++ce) {
                const int r = col_row[ce];
                const int eid = cur[static_cast<std::size_t>(r)]++;
                row_var[static_cast<std::size_t>(eid)] = j;
            }
        }
        int max_deg = 0;
        for (int r = 0; r < m; ++r) max_deg = std::max(max_deg, row_ptr[r + 1] - row_ptr[r]);
        L0_split.resize(static_cast<std::size_t>(n));
        priors_raw.resize(static_cast<std::size_t>(n));
        priors_small.resize(static_cast<std::size_t>(n));
        priors_flip.resize(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) {
            const double raw_p = priors[j];
            const double p_phys = (raw_p <= 0.0) ? 0.0 : ((raw_p >= 1.0) ? 1.0 : clamp_prob_safe(raw_p, 1e-300, max_phys_prob()));
            priors_raw[static_cast<std::size_t>(j)] = p_phys;
            double ps;
            uint8_t fl;
            if (priors_small_in != nullptr && priors_flip_in != nullptr) {
                const double raw_ps = priors_small_in[j];
                ps = (raw_ps <= 0.0) ? 0.0 : clamp_prob_safe(raw_ps, 1e-300, 0.5);
                fl = priors_flip_in[j] ? 1U : 0U;
            } else {
                fl = (raw_p > 0.5) ? 1U : 0U;
                const double raw_ps = fl ? (1.0 - raw_p) : raw_p;
                ps = (raw_ps <= 0.0) ? 0.0 : clamp_prob_safe(raw_ps, 1e-300, 0.5);
            }
            priors_small[static_cast<std::size_t>(j)] = ps;
            priors_flip[static_cast<std::size_t>(j)] = fl;
            const double p_bp = std::clamp(ps, 1e-12, 0.5);
            const double l0 = std::log((1.0 - p_bp) / p_bp);
            L0_split[static_cast<std::size_t>(j)] = static_cast<float>(fl ? -l0 : l0);
        }
        obs_limbs.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(std::max(0, n_limbs)), 0ULL);
        if (obs_flat && n_limbs > 0 && n > 0) {
            std::memcpy(obs_limbs.data(), obs_flat, obs_limbs.size() * sizeof(uint64_t));
        }

        L0.resize(static_cast<std::size_t>(n)); post.resize(static_cast<std::size_t>(n));
        best_post.resize(static_cast<std::size_t>(n)); c2v.resize(static_cast<std::size_t>(nnz));
        tanh_buf.resize(static_cast<std::size_t>(max_deg + 8)); pref.resize(static_cast<std::size_t>(max_deg + 8));
        suff.resize(static_cast<std::size_t>(max_deg + 8)); v_row.resize(static_cast<std::size_t>(max_deg + 8));
        prod_buf.resize(static_cast<std::size_t>(max_deg + 8)); flip.resize(static_cast<std::size_t>(n));
        s_eff.resize(static_cast<std::size_t>(m)); hard.resize(static_cast<std::size_t>(n));
        row_res.resize(static_cast<std::size_t>(m));
    }

    struct NmsOut {
        int rw = 0;
        int iters = 0;
        float min_abs_post = 0.0f;
    };

    NmsOut run_nms_polish_f32(
        const uint8_t* syn, const float* L_in,
        int max_iters, float scale, int stall_limit,
        float polish_margin, int polish_left_cfg,
        const int8_t* fixed_val = nullptr
    ) {
        if (nnz > 0) std::memset(c2v.data(), 0, static_cast<std::size_t>(nnz) * sizeof(float));
        if (n > 0) std::memset(hard.data(), 0, static_cast<std::size_t>(n));
        float* post_p = post.data();
        uint8_t* rr_p = row_res.data();
        uint8_t* hard_p = hard.data();
        const int32_t* cp = col_ptr.data();
        const int32_t* cr = col_row.data();
        const int32_t* rp = row_ptr.data();
        const int32_t* rv = row_var.data();
        float* c_p = c2v.data();
        constexpr float kFixedInf = 1e15f;

        if (m > 0) std::memcpy(rr_p, syn, static_cast<std::size_t>(m));
        int rw = 0;
        for (int r = 0; r < m; ++r) rw += rr_p[r];
        if (n > 0) std::memcpy(post_p, L_in, static_cast<std::size_t>(n) * sizeof(float));
        for (int j = 0; j < n; ++j) {
            bool set_one = false;
            if (fixed_val != nullptr && fixed_val[j] >= 0) {
                set_one = (fixed_val[j] != 0);
                post_p[j] = set_one ? -kFixedInf : kFixedInf;
            } else {
                set_one = (post_p[j] <= 0.0f);
            }
            if (__builtin_expect(set_one, 0)) {
                hard_p[j] = 1U;
                for (int ce = cp[j]; ce < cp[j + 1]; ++ce) {
                    const int r = cr[ce];
                    const uint8_t nr = rr_p[r] ^ 1U;
                    rr_p[r] = nr;
                    rw += nr ? 1 : -1;
                }
            }
        }

        auto calc_min_abs = [&]() noexcept -> float {
            float mn = std::numeric_limits<float>::infinity();
            for (int j = 0; j < n; ++j) {
                if (fixed_val != nullptr && fixed_val[j] >= 0) continue;
                const float ap = std::abs(post_p[j]);
                if (ap < mn) mn = ap;
            }
            return mn;
        };

        if (rw == 0) {
            const float mn = calc_min_abs();
            if (polish_margin <= 0.0f || mn >= polish_margin) return {0, 0, mn};
        }

        int best_rw = rw, stall = 0, it_done = 0, polish_left = -1;
        bool had_zero = (rw == 0);
        float best_zero_mn = had_zero ? calc_min_abs() : 0.0f;
        if (n > 0) std::memcpy(best_post.data(), post_p, static_cast<std::size_t>(n) * sizeof(float));

        constexpr float kInf = 1e30f;
        constexpr float kClip = 64.0f;
        float* vr = v_row.data();

        for (int it = 0; it < max_iters; ++it) {
            it_done = it + 1;
            for (int r = 0; r < m; ++r) {
                const int s = rp[r], t = rp[r + 1], deg = t - s;
                if (deg <= 0) continue;
                int sgn = syn[r] ? 1 : 0;
                float mn1 = kInf, mn2 = kInf;
                int min_k = -1;
                for (int k = 0; k < deg; ++k) {
                    const int e = s + k;
                    const int j = rv[e];
                    const float ve = (fixed_val != nullptr && fixed_val[j] >= 0)
                        ? ((fixed_val[j] != 0) ? -kFixedInf : kFixedInf)
                        : (post_p[j] - c_p[e]);
                    vr[k] = ve;
                    sgn += (ve <= 0.0f);
                    const float av = std::abs(ve);
                    if (av < mn1) { mn2 = mn1; mn1 = av; min_k = k; }
                    else if (av < mn2) { mn2 = av; }
                }
                const float m1s = std::min(mn1 * scale, kClip);
                const float m2s = std::min(mn2 * scale, kClip);
                for (int k = deg - 1; k >= 0; --k) {
                    const int e = s + k;
                    const int j = rv[e];
                    if (fixed_val != nullptr && fixed_val[j] >= 0) continue;
                    const float mag = (k == min_k) ? m2s : m1s;
                    const float nc = ((sgn + (vr[k] <= 0.0f)) & 1) ? -mag : mag;
                    const float old_c = c_p[e];
                    c_p[e] = nc;
                    const float np = post_p[j] + (nc - old_c);
                    post_p[j] = np;
                    const uint8_t hb = static_cast<uint8_t>(np <= 0.0f);
                    if (__builtin_expect(hb != hard_p[j], 0)) {
                        hard_p[j] = hb;
                        for (int ce = cp[j]; ce < cp[j + 1]; ++ce) {
                            const int rr = cr[ce];
                            const uint8_t nr = rr_p[rr] ^ 1U;
                            rr_p[rr] = nr;
                            rw += nr ? 1 : -1;
                        }
                    }
                }
                if (polish_margin <= 0.0f && __builtin_expect(rw == 0, 0)) break;
            }
            if (rw == 0) {
                const float mn = calc_min_abs();
                if (polish_margin <= 0.0f || mn >= polish_margin) return {0, it_done, mn};
                if (!had_zero || mn > best_zero_mn) {
                    had_zero = true;
                    best_zero_mn = mn;
                    if (n > 0) std::memcpy(best_post.data(), post_p, static_cast<std::size_t>(n) * sizeof(float));
                }
                if (polish_left < 0) {
                    if (polish_left_cfg <= 0) break;
                    polish_left = polish_left_cfg;
                } else if (--polish_left <= 0) {
                    break;
                }
                best_rw = 0; stall = 0;
                continue;
            }
            if (had_zero) break;
            if (rw < best_rw) {
                best_rw = rw; stall = 0;
                if (n > 0) std::memcpy(best_post.data(), post_p, static_cast<std::size_t>(n) * sizeof(float));
            } else if (stall_limit > 0 && ++stall >= stall_limit) {
                break;
            }
        }
        if (had_zero) {
            if (n > 0) std::memcpy(post_p, best_post.data(), static_cast<std::size_t>(n) * sizeof(float));
            for (int j = 0; j < n; ++j) {
                hard_p[j] = (fixed_val != nullptr && fixed_val[j] >= 0)
                    ? static_cast<uint8_t>(fixed_val[j] != 0)
                    : static_cast<uint8_t>(post_p[j] <= 0.0f);
            }
            return {0, it_done, best_zero_mn};
        }
        return {best_rw, it_done, 0.0f};
    }

    std::pair<bool, int> run_sp_f32(
        const uint8_t* syn, const double* priors_in, int max_iters,
        float rho, bool min_rw_snap, double* q_post_out, double* L_ext_out,
        float sp_margin_req = 0.0f
    ) {
        bool has_flip = false;
        if (m > 0) std::memcpy(s_eff.data(), syn, static_cast<std::size_t>(m));
        const int32_t* cp = col_ptr.data(); const int32_t* cr = col_row.data();
        const int32_t* rp = row_ptr.data(); const int32_t* rv = row_var.data();
        float* L0_p = L0.data(); float* post_p = post.data(); float* c_p = c2v.data();
        uint8_t* hard_p = hard.data(); uint8_t* rr_p = row_res.data();

        if (priors_in == nullptr) {
            for (int j = 0; j < n; ++j) {
                if (__builtin_expect(priors_flip[static_cast<std::size_t>(j)] != 0U, 0)) {
                    flip[j] = 1U; has_flip = true;
                    const double pe = std::clamp(priors_small[static_cast<std::size_t>(j)], 1e-12, 0.5);
                    L0_p[j] = static_cast<float>(std::log((1.0 - pe) / pe));
                    for (int ce = cp[j]; ce < cp[j + 1]; ++ce) s_eff[cr[ce]] ^= 1U;
                } else {
                    flip[j] = 0U;
                    L0_p[j] = L0_split[j];
                }
            }
        } else {
            for (int j = 0; j < n; ++j) {
                const double p = clamp_p64(priors_in[j]);
                if (__builtin_expect(p > 0.5, 0)) {
                    flip[j] = 1U; has_flip = true;
                    const double pe = 1.0 - p;
                    L0_p[j] = static_cast<float>(std::log((1.0 - pe) / pe));
                    for (int ce = cp[j]; ce < cp[j + 1]; ++ce) s_eff[cr[ce]] ^= 1U;
                } else {
                    flip[j] = 0U;
                    L0_p[j] = static_cast<float>(std::log((1.0 - p) / p));
                }
            }
        }

        if (n > 0) std::memcpy(post_p, L0_p, static_cast<std::size_t>(n) * sizeof(float));
        if (nnz > 0) std::memset(c_p, 0, static_cast<std::size_t>(nnz) * sizeof(float));
        if (n > 0) std::memset(hard_p, 0, static_cast<std::size_t>(n));
        if (m > 0) std::memcpy(rr_p, s_eff.data(), static_cast<std::size_t>(m));
        int weight = 0;
        for (int r = 0; r < m; ++r) weight += rr_p[r];
        const int init_weight = weight;

        const bool init_zero = (weight == 0);
        bool converged = init_zero;
        int iters_done = 0, min_weight = m + 1;
        bool has_best = false;
        float* th = tanh_buf.data(); float* pf = pref.data(); float* sf = suff.data();
        float* vr = v_row.data(); float* pb = prod_buf.data();

        for (int it = 0; it < max_iters; ++it) {
            if (init_zero && n > 0) {
                std::memcpy(best_post.data(), post_p, static_cast<std::size_t>(n) * sizeof(float));
            }
            iters_done = it + 1;
            for (int r = 0; r < m; ++r) {
                const int s0 = rp[r], s1 = rp[r + 1], d = s1 - s0;
                if (d <= 0) continue;
                const float sign = s_eff[r] ? -1.0f : 1.0f;
                for (int k = 0; k < d; ++k) {
                    const int e = s0 + k;
                    vr[k] = post_p[rv[e]] - c_p[e];
                }
                int k = 0;
#if GF_V2_NEON
                for (; k + 4 <= d; k += 4) vst1q_f32(th + k, fast_tanh_half_x4(vld1q_f32(vr + k)));
#endif
                for (; k < d; ++k) th[k] = fast_tanh_half_f32(vr[k]);
                pf[0] = 1.0f;
                for (int i = 0; i < d; ++i) pf[i + 1] = pf[i] * th[i];
                sf[d] = 1.0f;
                for (int i = d - 1; i >= 0; --i) sf[i] = sf[i + 1] * th[i];
                k = 0;
#if GF_V2_NEON
                const float32x4_t vsgn = vdupq_n_f32(sign);
                for (; k + 4 <= d; k += 4) {
                    const float32x4_t p4 = vmulq_f32(vsgn, vmulq_f32(vld1q_f32(pf + k), vld1q_f32(sf + k + 1)));
                    vst1q_f32(pb + k, fast_2atanh_x4(p4));
                }
#endif
                for (; k < d; ++k) pb[k] = fast_2atanh_f32(sign * pf[k] * sf[k + 1]);
                for (int i = 0; i < d; ++i) {
                    const int e = s0 + i, j = rv[e];
                    const float old_c = c_p[e];
                    const float new_c = old_c + rho * (pb[i] - old_c);
                    c_p[e] = new_c;
                    const float np = post_p[j] + (new_c - old_c);
                    post_p[j] = np;
                    const uint8_t hb = static_cast<uint8_t>(np < 0.0f);
                    if (__builtin_expect(hb != hard_p[j], 0)) {
                        hard_p[j] = hb;
                        for (int ce = cp[j]; ce < cp[j + 1]; ++ce) {
                            const int a = cr[ce];
                            const uint8_t nr = rr_p[a] ^ 1U;
                            rr_p[a] = nr;
                            weight += nr ? 1 : -1;
                        }
                    }
                }
            }
            if (init_zero) {
                float max_diff = 0.0f;
                for (int j = 0; j < n; ++j) {
                    const float prev_c = std::clamp(best_post[static_cast<std::size_t>(j)], -35.0f, 35.0f);
                    const float curr_c = std::clamp(post_p[j], -35.0f, 35.0f);
                    const float df = std::abs(curr_c - prev_c);
                    if (df > max_diff) max_diff = df;
                }
                if (weight == 0 && max_diff < 1e-6f) {
                    converged = true;
                    break;
                }
                continue;
            }
            if (weight == 0) {
                converged = true;
                if (sp_margin_req <= 0.0f) break;
                float mn_sp = std::numeric_limits<float>::infinity();
                for (int j = 0; j < n; ++j) {
                    const float ap = std::abs(post_p[j]);
                    if (ap < mn_sp) mn_sp = ap;
                }
                if (mn_sp >= sp_margin_req) break;
            }
            if (min_rw_snap && (weight < min_weight || (weight == min_weight && it < 10))) {
                min_weight = weight; has_best = true;
                if (n > 0) std::memcpy(best_post.data(), post_p, static_cast<std::size_t>(n) * sizeof(float));
            }
        }
        if (init_zero) converged = (weight == 0);
        if (q_post_out || L_ext_out) {
            const bool use_snap = (min_rw_snap && !converged && has_best);
            const float* src_post = use_snap ? best_post.data() : post_p;
            const double damp_ext = converged
                ? 1.0
                : std::clamp(1.0 - 1.35 * static_cast<double>(min_weight) / static_cast<double>(std::max(1, init_weight)), 0.0, 1.0);
            for (int j = 0; j < n; ++j) {
                const double l0 = static_cast<double>(L0_p[j]);
                const double ext_eff = damp_ext * (l0 - static_cast<double>(src_post[j]));
                if (!has_flip && q_post_out && !L_ext_out && src_post[j] > 20.0f) {
                    q_post_out[j] = 1e-12;
                    continue;
                }
                const double q_eff = clamp_p64(sigmoid_x64(-l0 + ext_eff));
                if (has_flip && flip[j]) {
                    if (q_post_out) q_post_out[j] = 1.0 - q_eff;
                    if (L_ext_out) L_ext_out[j] = -ext_eff;
                } else {
                    if (q_post_out) q_post_out[j] = q_eff;
                    if (L_ext_out) L_ext_out[j] = ext_eff;
                }
            }
        }
        return {converged, iters_done};
    }
};

struct SimpleE2WEngine {
    std::mutex mtx;
    SimpleBPGraph32 gA;
    SimpleBPGraph32 gB;

    std::vector<int32_t> am_acol, am_bcol;
    std::vector<double> am_p, am_p_eb1, am_p_eb0;
    std::vector<double> am_p_eb1_small, am_p_eb0_small;
    std::vector<uint8_t> am_p_eb1_flip, am_p_eb0_flip;
    std::vector<int32_t> bm_bcol, bm_acol;
    std::vector<double> bm_p, bm_p_ea1, bm_p_ea0;
    std::vector<double> bm_p_ea1_small, bm_p_ea0_small;
    std::vector<uint8_t> bm_p_ea1_flip, bm_p_ea0_flip;

    std::vector<int32_t> a_mech_ptr, a_mech_bcol;
    std::vector<double> a_mech_p, a_mech_eb1, a_mech_eb0;
    std::vector<double> a_mech_eb1_small, a_mech_eb0_small;
    std::vector<uint8_t> a_mech_eb1_flip, a_mech_eb0_flip;
    std::vector<int32_t> b2a_ptr, b2a_acol, coupled_cols_B;
    struct HelperLinearRule {
        int32_t target_bc = -1;
        uint8_t rhs = 0U;
        std::vector<int32_t> rows;
    };
    std::vector<std::pair<int32_t, int32_t>> unit_checks_B;
    std::vector<HelperLinearRule> null_rules_B;
    std::vector<HelperLinearRule> forced_coupled_rules_B;
    std::vector<uint8_t> bcol_has_zero_eb0;
    std::vector<int32_t> maybe_hard_cols_A;
    bool gB_all_le_half = true;
    bool gB_all_unit_determined = false;
    bool gB_has_zero_prior = false;
    bool gA_has_zero_prior = false;
    bool last_any_b_fixed = false;
    std::vector<int8_t> b_fixed_buf, s0_fixed_A, cond_fixed_A;
    std::vector<double> pa_sb0_small;
    std::vector<uint8_t> pa_sb0_flip;
    std::vector<float> LA_sb0_f32;

    std::vector<int32_t> b_mech_ptr, b_mech_acol;
    std::vector<double> b_mech_p, b_mech_ea1, b_mech_ea0;
    std::vector<double> b_mech_ea1_small, b_mech_ea0_small;
    std::vector<uint8_t> b_mech_ea1_flip, b_mech_ea0_flip;
    std::vector<int32_t> a2b_ptr, a2b_bcol, coupled_cols_A;
    std::vector<double> pb_sa0;

    std::vector<double> qA_buf, qB_buf, qB_0_buf, qB_1_buf, LextB_buf, pA_small_buf, pB_buf, s0_qB;
    std::vector<uint8_t> pA_flip_buf;
    std::vector<float> LA_dyn_f32, s0_LA_f32;
    std::vector<uint32_t> stamp_A, stamp_B;
    uint32_t cur_stamp_A = 1U, cur_stamp_B = 1U;
    std::vector<int32_t> dirty_A, dirty_B, s0_dirty_A, s0_dirty_B;

    void build_sparse_indices() {
        const int nA = gA.n, nB = gB.n;
        a_mech_ptr.assign(static_cast<std::size_t>(nA + 1), 0);
        for (int32_t ac : am_acol) a_mech_ptr[static_cast<std::size_t>(ac) + 1]++;
        for (int j = 0; j < nA; ++j) a_mech_ptr[static_cast<std::size_t>(j + 1)] += a_mech_ptr[static_cast<std::size_t>(j)];
        const std::size_t n_am = am_acol.size();
        if (am_p_eb1_small.size() != n_am || am_p_eb1_flip.size() != n_am) {
            am_p_eb1_small.resize(n_am); am_p_eb1_flip.resize(n_am);
            for (std::size_t i = 0; i < n_am; ++i) {
                const bool fl = (am_p_eb1[i] > 0.5);
                am_p_eb1_flip[i] = fl ? 1U : 0U;
                am_p_eb1_small[i] = fl ? (1.0 - am_p_eb1[i]) : am_p_eb1[i];
            }
        }
        if (am_p_eb0_small.size() != n_am || am_p_eb0_flip.size() != n_am) {
            am_p_eb0_small.resize(n_am); am_p_eb0_flip.resize(n_am);
            for (std::size_t i = 0; i < n_am; ++i) {
                const bool fl = (am_p_eb0[i] > 0.5);
                am_p_eb0_flip[i] = fl ? 1U : 0U;
                am_p_eb0_small[i] = fl ? (1.0 - am_p_eb0[i]) : am_p_eb0[i];
            }
        }
        a_mech_bcol.resize(n_am); a_mech_p.resize(n_am); a_mech_eb1.resize(n_am); a_mech_eb0.resize(n_am);
        a_mech_eb1_small.resize(n_am); a_mech_eb1_flip.resize(n_am);
        a_mech_eb0_small.resize(n_am); a_mech_eb0_flip.resize(n_am);
        {
            std::vector<int32_t> cur = a_mech_ptr;
            for (std::size_t i = 0; i < n_am; ++i) {
                const int pos = cur[static_cast<std::size_t>(am_acol[i])]++;
                a_mech_bcol[pos] = am_bcol[i]; a_mech_p[pos] = am_p[i];
                a_mech_eb1[pos] = am_p_eb1[i]; a_mech_eb0[pos] = am_p_eb0[i];
                a_mech_eb1_small[pos] = am_p_eb1_small[i]; a_mech_eb1_flip[pos] = am_p_eb1_flip[i];
                a_mech_eb0_small[pos] = am_p_eb0_small[i]; a_mech_eb0_flip[pos] = am_p_eb0_flip[i];
            }
        }
        std::vector<std::vector<int32_t>> b2a_tmp(static_cast<std::size_t>(nB));
        for (std::size_t i = 0; i < n_am; ++i) if (am_bcol[i] >= 0) b2a_tmp[am_bcol[i]].push_back(am_acol[i]);
        b2a_ptr.assign(static_cast<std::size_t>(nB + 1), 0);
        coupled_cols_B.clear();
        for (int bc = 0; bc < nB; ++bc) {
            auto& v = b2a_tmp[bc];
            if (!v.empty()) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); coupled_cols_B.push_back(bc); }
            b2a_ptr[bc + 1] = b2a_ptr[bc] + static_cast<int32_t>(v.size());
        }
        b2a_acol.reserve(static_cast<std::size_t>(b2a_ptr[nB]));
        for (int bc = 0; bc < nB; ++bc) for (int32_t ac : b2a_tmp[bc]) b2a_acol.push_back(ac);

        unit_checks_B.clear();
        std::vector<uint8_t> is_unit_col_B(static_cast<std::size_t>(nB), 0U);
        for (int r = 0; r < gB.m; ++r) {
            if (gB.row_ptr[static_cast<std::size_t>(r) + 1U] - gB.row_ptr[static_cast<std::size_t>(r)] == 1) {
                const int32_t bc = gB.row_var[static_cast<std::size_t>(gB.row_ptr[static_cast<std::size_t>(r)])];
                unit_checks_B.emplace_back(r, bc);
                if (bc >= 0 && bc < nB) is_unit_col_B[static_cast<std::size_t>(bc)] = 1U;
            }
        }
        gB_all_le_half = true;
        gB_has_zero_prior = false;
        for (int bc = 0; bc < nB; ++bc) {
            if (gB.priors_flip[static_cast<std::size_t>(bc)] != 0U) gB_all_le_half = false;
            if (gB.priors_small[static_cast<std::size_t>(bc)] <= 0.0) {
                gB_has_zero_prior = true;
                if (gB.priors_flip[static_cast<std::size_t>(bc)] == 0U) {
                    is_unit_col_B[static_cast<std::size_t>(bc)] = 1U;
                }
            }
        }
        gA_has_zero_prior = false;
        for (int ac = 0; ac < nA; ++ac) {
            if (gA.priors_small[static_cast<std::size_t>(ac)] <= 0.0) { gA_has_zero_prior = true; break; }
        }
        build_helper_linear_rules();
        gB_all_unit_determined = !coupled_cols_B.empty() && gB_all_le_half && null_rules_B.empty();
        if (gB_all_unit_determined) {
            for (int32_t bc : coupled_cols_B) {
                if (!is_unit_col_B[static_cast<std::size_t>(bc)]) { gB_all_unit_determined = false; break; }
            }
        }

        pa_sb0_small.resize(static_cast<std::size_t>(nA));
        pa_sb0_flip.resize(static_cast<std::size_t>(nA));
        LA_sb0_f32.resize(static_cast<std::size_t>(nA));
        for (int ac = 0; ac < nA; ++ac) {
            bool has_b = false;
            for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                if (a_mech_bcol[k] >= 0) { has_b = true; break; }
            }
            double ps;
            uint8_t fl;
            if (!has_b) {
                ps = gA.priors_small[static_cast<std::size_t>(ac)];
                fl = gA.priors_flip[static_cast<std::size_t>(ac)];
            } else {
                double odd = 0.0;
                bool pflip = false;
                for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                    if (a_mech_bcol[k] >= 0) {
                        odd = parity_combine_oriented_step(odd, pflip, a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U);
                    } else {
                        odd = parity_combine_oriented_step(odd, pflip, a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U);
                    }
                }
                ps = std::clamp(odd, 0.0, 0.5);
                fl = (pflip && ps < 0.5) ? 1U : 0U;
            }
            pa_sb0_small[ac] = ps;
            pa_sb0_flip[ac] = fl;
            const double p_bp = std::clamp(ps, 1e-12, 0.5);
            const double l0 = std::log((1.0 - p_bp) / p_bp);
            LA_sb0_f32[ac] = static_cast<float>(fl ? -l0 : l0);
        }

        b_mech_ptr.assign(static_cast<std::size_t>(nB + 1), 0);
        for (int32_t bc : bm_bcol) b_mech_ptr[static_cast<std::size_t>(bc) + 1]++;
        for (int j = 0; j < nB; ++j) b_mech_ptr[static_cast<std::size_t>(j + 1)] += b_mech_ptr[static_cast<std::size_t>(j)];
        const std::size_t n_bm = bm_bcol.size();
        if (bm_p_ea1_small.size() != n_bm || bm_p_ea1_flip.size() != n_bm) {
            bm_p_ea1_small.resize(n_bm); bm_p_ea1_flip.resize(n_bm);
            for (std::size_t i = 0; i < n_bm; ++i) {
                const bool fl = (bm_p_ea1[i] > 0.5);
                bm_p_ea1_flip[i] = fl ? 1U : 0U;
                bm_p_ea1_small[i] = fl ? (1.0 - bm_p_ea1[i]) : bm_p_ea1[i];
            }
        }
        if (bm_p_ea0_small.size() != n_bm || bm_p_ea0_flip.size() != n_bm) {
            bm_p_ea0_small.resize(n_bm); bm_p_ea0_flip.resize(n_bm);
            for (std::size_t i = 0; i < n_bm; ++i) {
                const bool fl = (bm_p_ea0[i] > 0.5);
                bm_p_ea0_flip[i] = fl ? 1U : 0U;
                bm_p_ea0_small[i] = fl ? (1.0 - bm_p_ea0[i]) : bm_p_ea0[i];
            }
        }
        b_mech_acol.resize(n_bm); b_mech_p.resize(n_bm); b_mech_ea1.resize(n_bm); b_mech_ea0.resize(n_bm);
        b_mech_ea1_small.resize(n_bm); b_mech_ea1_flip.resize(n_bm);
        b_mech_ea0_small.resize(n_bm); b_mech_ea0_flip.resize(n_bm);
        {
            std::vector<int32_t> cur = b_mech_ptr;
            for (std::size_t i = 0; i < n_bm; ++i) {
                const int pos = cur[static_cast<std::size_t>(bm_bcol[i])]++;
                b_mech_acol[pos] = bm_acol[i]; b_mech_p[pos] = bm_p[i];
                b_mech_ea1[pos] = bm_p_ea1[i]; b_mech_ea0[pos] = bm_p_ea0[i];
                b_mech_ea1_small[pos] = bm_p_ea1_small[i]; b_mech_ea1_flip[pos] = bm_p_ea1_flip[i];
                b_mech_ea0_small[pos] = bm_p_ea0_small[i]; b_mech_ea0_flip[pos] = bm_p_ea0_flip[i];
            }
        }
        std::vector<std::vector<int32_t>> a2b_tmp(static_cast<std::size_t>(nA));
        for (std::size_t i = 0; i < n_bm; ++i) if (bm_acol[i] >= 0) a2b_tmp[bm_acol[i]].push_back(bm_bcol[i]);
        a2b_ptr.assign(static_cast<std::size_t>(nA + 1), 0);
        coupled_cols_A.clear();
        for (int ac = 0; ac < nA; ++ac) {
            auto& v = a2b_tmp[ac];
            if (!v.empty()) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); coupled_cols_A.push_back(ac); }
            a2b_ptr[ac + 1] = a2b_ptr[ac] + static_cast<int32_t>(v.size());
        }
        a2b_bcol.reserve(static_cast<std::size_t>(a2b_ptr[nA]));
        for (int ac = 0; ac < nA; ++ac) for (int32_t bc : a2b_tmp[ac]) a2b_bcol.push_back(bc);

        pb_sa0.resize(static_cast<std::size_t>(nB));
        for (int bc = 0; bc < nB; ++bc) {
            if (b_mech_ptr[bc] == b_mech_ptr[bc + 1]) {
                pb_sa0[bc] = gB.priors_raw[static_cast<std::size_t>(bc)];
            } else {
                double odd = 0.0;
                bool pflip = false;
                for (int k = b_mech_ptr[bc]; k < b_mech_ptr[bc + 1]; ++k) {
                    if (b_mech_acol[k] >= 0) {
                        odd = parity_combine_oriented_step(odd, pflip, b_mech_ea0_small[k], b_mech_ea0_flip[k] != 0U);
                    } else {
                        odd = parity_combine_oriented_step(odd, pflip, b_mech_ea0_small[k], b_mech_ea0_flip[k] != 0U);
                    }
                }
                pb_sa0[bc] = parity_combine_finish(odd, pflip);
            }
        }

        bcol_has_zero_eb0.assign(static_cast<std::size_t>(nB), 0U);
        for (int32_t bc : coupled_cols_B) {
            for (int k = b2a_ptr[bc]; k < b2a_ptr[bc + 1]; ++k) {
                const int32_t ac = b2a_acol[k];
                if (pa_sb0_small[static_cast<std::size_t>(ac)] <= 0.0) {
                    bcol_has_zero_eb0[static_cast<std::size_t>(bc)] = 1U;
                    break;
                }
            }
        }
        maybe_hard_cols_A.clear();
        for (int ac = 0; ac < nA; ++ac) {
            bool maybe = (gA.priors_small[static_cast<std::size_t>(ac)] <= 0.0 ||
                          pa_sb0_small[static_cast<std::size_t>(ac)] <= 0.0);
            if (!maybe) {
                for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                    if (a_mech_eb0_small[k] <= 0.0 || a_mech_eb1_small[k] <= 0.0) {
                        maybe = true;
                        break;
                    }
                }
            }
            if (maybe) maybe_hard_cols_A.push_back(ac);
        }
        b_fixed_buf.assign(static_cast<std::size_t>(nB), static_cast<int8_t>(-1));
        s0_fixed_A.assign(static_cast<std::size_t>(nA), static_cast<int8_t>(-1));
        cond_fixed_A.assign(static_cast<std::size_t>(nA), static_cast<int8_t>(-1));

        qA_buf.resize(static_cast<std::size_t>(nA));
        qB_buf.resize(static_cast<std::size_t>(nB));
        qB_0_buf.resize(static_cast<std::size_t>(nB));
        qB_1_buf.resize(static_cast<std::size_t>(nB));
        LextB_buf.resize(static_cast<std::size_t>(nB));
        pA_small_buf.resize(static_cast<std::size_t>(nA));
        pA_flip_buf.resize(static_cast<std::size_t>(nA));
        pB_buf.resize(static_cast<std::size_t>(nB));
        LA_dyn_f32 = LA_sb0_f32;
        s0_LA_f32 = LA_sb0_f32;
        s0_qB.assign(static_cast<std::size_t>(nB), 0.0);
        stamp_A.assign(static_cast<std::size_t>(nA), 0U); stamp_B.assign(static_cast<std::size_t>(nB), 0U);
        std::fill(qB_buf.begin(), qB_buf.end(), 0.0);
    }

    uint32_t next_stamp_A() noexcept {
        if (++cur_stamp_A == 0U) { std::fill(stamp_A.begin(), stamp_A.end(), 0U); cur_stamp_A = 1U; }
        return cur_stamp_A;
    }
    uint32_t next_stamp_B() noexcept {
        if (++cur_stamp_B == 0U) { std::fill(stamp_B.begin(), stamp_B.end(), 0U); cur_stamp_B = 1U; }
        return cur_stamp_B;
    }

    void build_helper_linear_rules() {
        null_rules_B.clear();
        forced_coupled_rules_B.clear();
        const int mB = gB.m, nB = gB.n;
        if (mB <= 0) return;

        const std::size_t m_words = static_cast<std::size_t>((mB + 63) / 64);
        auto first_bit = [](const std::vector<uint64_t>& v) noexcept -> int {
            for (std::size_t w = 0; w < v.size(); ++w) {
                if (v[w] != 0ULL) return static_cast<int>(w * 64U) + __builtin_ctzll(v[w]);
            }
            return -1;
        };
        auto xor_into = [](std::vector<uint64_t>& dst, const std::vector<uint64_t>& src) noexcept {
            for (std::size_t w = 0; w < dst.size(); ++w) dst[w] ^= src[w];
        };
        auto extract_bits = [](const std::vector<uint64_t>& v) -> std::vector<int32_t> {
            std::vector<int32_t> out;
            for (std::size_t w = 0; w < v.size(); ++w) {
                uint64_t x = v[w];
                while (x != 0ULL) {
                    const int b = __builtin_ctzll(x);
                    out.push_back(static_cast<int32_t>(w * 64U) + b);
                    x &= (x - 1ULL);
                }
            }
            return out;
        };

        std::vector<uint8_t> is_coupled(static_cast<std::size_t>(nB), 0U);
        for (int32_t bc : coupled_cols_B) is_coupled[static_cast<std::size_t>(bc)] = 1U;

        std::vector<uint64_t> fixed_rhs_mask(m_words, 0ULL);
        std::vector<int32_t> free_uncoupled;
        std::vector<int32_t> free_coupled;
        free_uncoupled.reserve(static_cast<std::size_t>(nB));
        free_coupled.reserve(coupled_cols_B.size());
        for (int bc = 0; bc < nB; ++bc) {
            if (gB.priors_small[static_cast<std::size_t>(bc)] <= 0.0) {
                if (gB.priors_flip[static_cast<std::size_t>(bc)] != 0U) {
                    for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                        const int r = gB.col_row[ce];
                        fixed_rhs_mask[static_cast<std::size_t>(r >> 6)] ^= (1ULL << (r & 63));
                    }
                }
                continue;
            }
            if (is_coupled[static_cast<std::size_t>(bc)]) free_coupled.push_back(bc);
            else free_uncoupled.push_back(bc);
        }

        // Fast exact two-basis certificate on all free columns M = [U | C]:
        // Build maximal independent column basis S1 (U first, weight ascending), then
        // maximal independent column basis S2 of M \ S1.
        // If |S1| == mB and |S2| == mB, then rank(M) == mB (no null rules) AND every
        // column lies in the span of the other basis (zero forced columns) in O(mB * nnz).
        // Otherwise, restricting to S1 U S2 (<= 2*mB cols) preserves both rowspace rank and
        // every forced-column condition exactly.
        auto cmp_col_deg = [&](int32_t a, int32_t b) {
            const int da = gB.col_ptr[a + 1] - gB.col_ptr[a];
            const int db = gB.col_ptr[b + 1] - gB.col_ptr[b];
            return (da != db) ? (da < db) : (a < b);
        };
        std::sort(free_uncoupled.begin(), free_uncoupled.end(), cmp_col_deg);
        std::sort(free_coupled.begin(), free_coupled.end(), cmp_col_deg);

        std::vector<int32_t> all_free;
        all_free.reserve(free_uncoupled.size() + free_coupled.size());
        all_free.insert(all_free.end(), free_uncoupled.begin(), free_uncoupled.end());
        all_free.insert(all_free.end(), free_coupled.begin(), free_coupled.end());

        std::vector<int> piv1(static_cast<std::size_t>(mB), -1);
        std::vector<std::vector<uint64_t>> basis1;
        basis1.reserve(static_cast<std::size_t>(mB));
        std::vector<int32_t> s1_cols;
        s1_cols.reserve(static_cast<std::size_t>(mB));
        std::vector<int32_t> rem_after_s1;
        rem_after_s1.reserve(all_free.size());
        std::vector<uint64_t> work(m_words, 0ULL);

        for (int32_t bc : all_free) {
            if (gB.col_ptr[bc] == gB.col_ptr[bc + 1]) continue;
            if (static_cast<int>(s1_cols.size()) == mB) {
                rem_after_s1.push_back(bc);
                continue;
            }
            std::fill(work.begin(), work.end(), 0ULL);
            for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                const int r = gB.col_row[ce];
                work[static_cast<std::size_t>(r >> 6)] ^= (1ULL << (r & 63));
            }
            bool added = false;
            while (true) {
                const int b = first_bit(work);
                if (b < 0) break;
                const int idx = piv1[static_cast<std::size_t>(b)];
                if (idx < 0) {
                    piv1[static_cast<std::size_t>(b)] = static_cast<int>(basis1.size());
                    basis1.push_back(work);
                    s1_cols.push_back(bc);
                    added = true;
                    break;
                }
                xor_into(work, basis1[static_cast<std::size_t>(idx)]);
            }
            if (!added) rem_after_s1.push_back(bc);
        }

        std::vector<int> piv2(static_cast<std::size_t>(mB), -1);
        std::vector<std::vector<uint64_t>> basis2;
        basis2.reserve(static_cast<std::size_t>(mB));
        std::vector<int32_t> s2_cols;
        s2_cols.reserve(static_cast<std::size_t>(mB));
        for (int32_t bc : rem_after_s1) {
            if (static_cast<int>(s2_cols.size()) == mB) break;
            std::fill(work.begin(), work.end(), 0ULL);
            for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                const int r = gB.col_row[ce];
                work[static_cast<std::size_t>(r >> 6)] ^= (1ULL << (r & 63));
            }
            while (true) {
                const int b = first_bit(work);
                if (b < 0) break;
                const int idx = piv2[static_cast<std::size_t>(b)];
                if (idx < 0) {
                    piv2[static_cast<std::size_t>(b)] = static_cast<int>(basis2.size());
                    basis2.push_back(work);
                    s2_cols.push_back(bc);
                    break;
                }
                xor_into(work, basis2[static_cast<std::size_t>(idx)]);
            }
        }
        if (static_cast<int>(s1_cols.size()) == mB && static_cast<int>(s2_cols.size()) == mB) {
            return;
        }

        // Exact reduction on S1 U S2 (<= 2 * mB columns): split back into uncoupled U and coupled C.
        std::vector<int32_t> red_uncoupled, red_coupled;
        red_uncoupled.reserve(s1_cols.size() + s2_cols.size());
        red_coupled.reserve(s1_cols.size() + s2_cols.size());
        for (int32_t bc : s1_cols) {
            if (is_coupled[static_cast<std::size_t>(bc)]) red_coupled.push_back(bc);
            else red_uncoupled.push_back(bc);
        }
        for (int32_t bc : s2_cols) {
            if (is_coupled[static_cast<std::size_t>(bc)]) red_coupled.push_back(bc);
            else red_uncoupled.push_back(bc);
        }
        free_uncoupled.swap(red_uncoupled);
        free_coupled.swap(red_coupled);

        // Phase 1: check column rank of reduced uncoupled helper columns U.
        std::vector<int> piv_to_basis(static_cast<std::size_t>(mB), -1);
        std::vector<std::vector<uint64_t>> u_basis;
        std::vector<int32_t> u_indep;
        u_basis.reserve(static_cast<std::size_t>(mB));
        u_indep.reserve(static_cast<std::size_t>(mB));
        for (int32_t bc : free_uncoupled) {
            if (gB.col_ptr[bc] == gB.col_ptr[bc + 1]) continue;
            std::fill(work.begin(), work.end(), 0ULL);
            for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                const int r = gB.col_row[ce];
                work[static_cast<std::size_t>(r >> 6)] ^= (1ULL << (r & 63));
            }
            while (true) {
                const int b = first_bit(work);
                if (b < 0) break;
                const int idx = piv_to_basis[static_cast<std::size_t>(b)];
                if (idx < 0) {
                    piv_to_basis[static_cast<std::size_t>(b)] = static_cast<int>(u_basis.size());
                    u_basis.push_back(work);
                    u_indep.push_back(bc);
                    break;
                }
                xor_into(work, u_basis[static_cast<std::size_t>(idx)]);
            }
            if (static_cast<int>(u_indep.size()) == mB) {
                return;
            }
        }

        // Phase 2: exact left-nullspace basis N_U of U (k = mB - r_U rows).
        const int rU = static_cast<int>(u_indep.size());
        std::vector<std::vector<uint64_t>> UT(static_cast<std::size_t>(rU), std::vector<uint64_t>(m_words, 0ULL));
        for (int i = 0; i < rU; ++i) {
            const int32_t bc = u_indep[static_cast<std::size_t>(i)];
            for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                const int r = gB.col_row[ce];
                UT[static_cast<std::size_t>(i)][static_cast<std::size_t>(r >> 6)] ^= (1ULL << (r & 63));
            }
        }
        std::vector<int> ut_piv(static_cast<std::size_t>(rU), -1);
        std::vector<uint8_t> is_piv_row(static_cast<std::size_t>(mB), 0U);
        for (int i = 0; i < rU; ++i) {
            const int p = first_bit(UT[static_cast<std::size_t>(i)]);
            if (p < 0) continue;
            ut_piv[static_cast<std::size_t>(i)] = p;
            is_piv_row[static_cast<std::size_t>(p)] = 1U;
            const std::size_t pw = static_cast<std::size_t>(p >> 6);
            const uint64_t pb = 1ULL << (p & 63);
            for (int j = 0; j < rU; ++j) {
                if (j != i && (UT[static_cast<std::size_t>(j)][pw] & pb) != 0ULL) {
                    xor_into(UT[static_cast<std::size_t>(j)], UT[static_cast<std::size_t>(i)]);
                }
            }
        }

        std::vector<int> non_piv_rows;
        non_piv_rows.reserve(static_cast<std::size_t>(mB - rU));
        for (int r = 0; r < mB; ++r) if (!is_piv_row[static_cast<std::size_t>(r)]) non_piv_rows.push_back(r);
        const int k = static_cast<int>(non_piv_rows.size());
        if (k <= 0) return;

        std::vector<std::vector<uint64_t>> NU(static_cast<std::size_t>(k), std::vector<uint64_t>(m_words, 0ULL));
        std::vector<uint8_t> nu_rhs(static_cast<std::size_t>(k), 0U);
        std::vector<std::vector<int>> row_to_nu(static_cast<std::size_t>(mB));
        for (int a = 0; a < k; ++a) {
            const int q = non_piv_rows[static_cast<std::size_t>(a)];
            const std::size_t qw = static_cast<std::size_t>(q >> 6);
            const uint64_t qb = 1ULL << (q & 63);
            NU[static_cast<std::size_t>(a)][qw] |= qb;
            for (int i = 0; i < rU; ++i) {
                const int p = ut_piv[static_cast<std::size_t>(i)];
                if (p >= 0 && (UT[static_cast<std::size_t>(i)][qw] & qb) != 0ULL) {
                    NU[static_cast<std::size_t>(a)][static_cast<std::size_t>(p >> 6)] |= (1ULL << (p & 63));
                }
            }
            int par = 0;
            for (std::size_t w = 0; w < m_words; ++w) {
                par ^= (__builtin_popcountll(NU[static_cast<std::size_t>(a)][w] & fixed_rhs_mask[w]) & 1);
            }
            nu_rhs[static_cast<std::size_t>(a)] = static_cast<uint8_t>(par & 1);
            for (int32_t r : extract_bits(NU[static_cast<std::size_t>(a)])) {
                row_to_nu[static_cast<std::size_t>(r)].push_back(a);
            }
        }

        // Phase 3: exact Gauss-Jordan RREF on C2 = N_U * C (k rows x n_fc free coupled columns).
        const int n_fc = static_cast<int>(free_coupled.size());
        const std::size_t c_words = static_cast<std::size_t>((n_fc + 63) / 64);
        std::vector<std::vector<uint64_t>> C2(static_cast<std::size_t>(k), std::vector<uint64_t>(c_words, 0ULL));
        for (int ci = 0; ci < n_fc; ++ci) {
            const int32_t bc = free_coupled[static_cast<std::size_t>(ci)];
            const std::size_t cw = static_cast<std::size_t>(ci >> 6);
            const uint64_t cb = 1ULL << (ci & 63);
            for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                const int r = gB.col_row[ce];
                for (int a : row_to_nu[static_cast<std::size_t>(r)]) {
                    C2[static_cast<std::size_t>(a)][cw] ^= cb;
                }
            }
        }
        if (n_fc > 0) {
            for (int a = 0; a < k; ++a) {
                const int pc = first_bit(C2[static_cast<std::size_t>(a)]);
                if (pc < 0) continue;
                const std::size_t pw = static_cast<std::size_t>(pc >> 6);
                const uint64_t pb = 1ULL << (pc & 63);
                for (int b = 0; b < k; ++b) {
                    if (b != a && (C2[static_cast<std::size_t>(b)][pw] & pb) != 0ULL) {
                        xor_into(C2[static_cast<std::size_t>(b)], C2[static_cast<std::size_t>(a)]);
                        xor_into(NU[static_cast<std::size_t>(b)], NU[static_cast<std::size_t>(a)]);
                        nu_rhs[static_cast<std::size_t>(b)] ^= nu_rhs[static_cast<std::size_t>(a)];
                    }
                }
            }
        }

        for (int a = 0; a < k; ++a) {
            int wt = 0;
            int only_ci = -1;
            for (std::size_t w = 0; w < c_words; ++w) {
                const uint64_t x = C2[static_cast<std::size_t>(a)][w];
                if (x != 0ULL) {
                    wt += __builtin_popcountll(x);
                    if (wt == 1) only_ci = static_cast<int>(w * 64U) + __builtin_ctzll(x);
                }
            }
            if (wt == 0) {
                HelperLinearRule rule;
                rule.target_bc = -1;
                rule.rhs = nu_rhs[static_cast<std::size_t>(a)];
                rule.rows = extract_bits(NU[static_cast<std::size_t>(a)]);
                null_rules_B.push_back(std::move(rule));
            } else if (wt == 1 && only_ci >= 0) {
                HelperLinearRule rule;
                rule.target_bc = free_coupled[static_cast<std::size_t>(only_ci)];
                rule.rhs = nu_rhs[static_cast<std::size_t>(a)];
                rule.rows = extract_bits(NU[static_cast<std::size_t>(a)]);
                forced_coupled_rules_B.push_back(std::move(rule));
            }
        }
    }

    bool compute_hard_fixed(
        const uint8_t* sb,
        int use_comp,
        std::vector<int8_t>& fixed_A,
        bool& any_fixed_A
    ) {
        const int nA = gA.n, nB = gB.n;
        any_fixed_A = false;
        last_any_b_fixed = false;
        std::fill(b_fixed_buf.begin(), b_fixed_buf.end(), static_cast<int8_t>(-1));
        std::fill(fixed_A.begin(), fixed_A.end(), static_cast<int8_t>(-1));

        if (use_comp != 0 && !null_rules_B.empty()) {
            for (const auto& rule : null_rules_B) {
                uint8_t par = 0U;
                if (sb != nullptr) {
                    for (int32_t r : rule.rows) par ^= (sb[r] != 0U) ? 1U : 0U;
                }
                if (par != rule.rhs) return false;
            }
        }

        const bool check_b = (
            use_comp != 0 && gB.m > 0 && nB > 0 &&
            (!unit_checks_B.empty() || gB_has_zero_prior || !forced_coupled_rules_B.empty())
        );
        if (check_b) {
            std::vector<int32_t> queue;
            queue.reserve(unit_checks_B.size() + forced_coupled_rules_B.size() + 8U);
            if (gB_has_zero_prior) {
                for (int bc = 0; bc < nB; ++bc) {
                    if (gB.priors_small[static_cast<std::size_t>(bc)] <= 0.0) {
                        const int8_t fv = gB.priors_flip[static_cast<std::size_t>(bc)] ? 1 : 0;
                        b_fixed_buf[static_cast<std::size_t>(bc)] = fv;
                        queue.push_back(bc);
                    }
                }
            }
            for (const auto& ur : unit_checks_B) {
                const int8_t fv = (sb != nullptr && sb[ur.first] != 0U) ? 1 : 0;
                const int32_t bc = ur.second;
                if (b_fixed_buf[static_cast<std::size_t>(bc)] >= 0) {
                    if (b_fixed_buf[static_cast<std::size_t>(bc)] != fv) return false;
                } else {
                    b_fixed_buf[static_cast<std::size_t>(bc)] = fv;
                    queue.push_back(bc);
                }
            }
            for (const auto& rule : forced_coupled_rules_B) {
                uint8_t par = rule.rhs;
                if (sb != nullptr) {
                    for (int32_t r : rule.rows) par ^= (sb[r] != 0U) ? 1U : 0U;
                }
                const int8_t fv = static_cast<int8_t>(par & 1U);
                const int32_t bc = rule.target_bc;
                if (b_fixed_buf[static_cast<std::size_t>(bc)] >= 0) {
                    if (b_fixed_buf[static_cast<std::size_t>(bc)] != fv) return false;
                } else {
                    b_fixed_buf[static_cast<std::size_t>(bc)] = fv;
                    queue.push_back(bc);
                }
            }
            // Iterative unit propagation on D_B for any forced helper chain.
            if (!queue.empty()) {
                last_any_b_fixed = true;
                std::vector<int32_t> rem_deg(static_cast<std::size_t>(gB.m), 0);
                std::vector<uint8_t> rem_rhs(static_cast<std::size_t>(gB.m), 0U);
                for (int r = 0; r < gB.m; ++r) {
                    rem_deg[static_cast<std::size_t>(r)] = gB.row_ptr[static_cast<std::size_t>(r) + 1U] - gB.row_ptr[static_cast<std::size_t>(r)];
                    rem_rhs[static_cast<std::size_t>(r)] = (sb != nullptr && sb[r] != 0U) ? 1U : 0U;
                }
                std::size_t qh = 0;
                while (qh < queue.size()) {
                    const int32_t bc = queue[qh++];
                    const uint8_t bit = static_cast<uint8_t>(b_fixed_buf[static_cast<std::size_t>(bc)]);
                    for (int ce = gB.col_ptr[bc]; ce < gB.col_ptr[bc + 1]; ++ce) {
                        const int r = gB.col_row[ce];
                        rem_rhs[static_cast<std::size_t>(r)] ^= bit;
                        const int32_t nd = --rem_deg[static_cast<std::size_t>(r)];
                        if (nd == 0) {
                            if (rem_rhs[static_cast<std::size_t>(r)] != 0U) return false;
                        } else if (nd == 1) {
                            for (int e = gB.row_ptr[r]; e < gB.row_ptr[r + 1]; ++e) {
                                const int32_t nb = gB.row_var[e];
                                if (b_fixed_buf[static_cast<std::size_t>(nb)] < 0) {
                                    b_fixed_buf[static_cast<std::size_t>(nb)] = static_cast<int8_t>(rem_rhs[static_cast<std::size_t>(r)]);
                                    queue.push_back(nb);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (maybe_hard_cols_A.empty()) return true;
        if (!check_b && !gA_has_zero_prior) return true;

        for (int32_t ac : maybe_hard_cols_A) {
            if (use_comp == 0 || gB.m == 0) {
                if (gA.priors_small[static_cast<std::size_t>(ac)] <= 0.0) {
                    fixed_A[static_cast<std::size_t>(ac)] = gA.priors_flip[static_cast<std::size_t>(ac)] ? 1 : 0;
                    any_fixed_A = true;
                }
                continue;
            }
            bool can0 = true, can1 = false;
            for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                const int32_t bc = a_mech_bcol[k];
                bool m0 = true, m1 = true;
                const bool eb0_z = (a_mech_eb0_small[k] <= 0.0);
                const bool eb0_c0 = !(eb0_z && a_mech_eb0_flip[k] != 0U);
                const bool eb0_c1 = !(eb0_z && a_mech_eb0_flip[k] == 0U);
                if (bc < 0) {
                    m0 = eb0_c0; m1 = eb0_c1;
                } else {
                    const int8_t bf = b_fixed_buf[static_cast<std::size_t>(bc)];
                    const bool eb1_z = (a_mech_eb1_small[k] <= 0.0);
                    const bool eb1_c0 = !(eb1_z && a_mech_eb1_flip[k] != 0U);
                    const bool eb1_c1 = !(eb1_z && a_mech_eb1_flip[k] == 0U);
                    if (bf == 0) { m0 = eb0_c0; m1 = eb0_c1; }
                    else if (bf == 1) { m0 = eb1_c0; m1 = eb1_c1; }
                    else { m0 = eb0_c0 || eb1_c0; m1 = eb0_c1 || eb1_c1; }
                }
                const bool n0 = (can0 && m0) || (can1 && m1);
                const bool n1 = (can0 && m1) || (can1 && m0);
                can0 = n0; can1 = n1;
            }
            if (!can0 && !can1) return false;
            if (!can1) { fixed_A[static_cast<std::size_t>(ac)] = 0; any_fixed_A = true; }
            else if (!can0) { fixed_A[static_cast<std::size_t>(ac)] = 1; any_fixed_A = true; }
        }
        return true;
    }

    void map_qb_to_pa_sparse(const double* qB_0, const double* qB_1, double* pA_small, uint8_t* pA_flip, double q_thresh = 1e-7) {
        if (gA.n > 0) {
            std::memcpy(pA_small, pa_sb0_small.data(), static_cast<std::size_t>(gA.n) * sizeof(double));
            std::memcpy(pA_flip, pa_sb0_flip.data(), static_cast<std::size_t>(gA.n) * sizeof(uint8_t));
        }
        const uint32_t st = next_stamp_A();
        dirty_A.clear();
        for (int32_t bc : coupled_cols_B) {
            if (qB_1[bc] > q_thresh || (bcol_has_zero_eb0[static_cast<std::size_t>(bc)] && qB_1[bc] > 0.0)) {
                for (int k = b2a_ptr[bc]; k < b2a_ptr[bc + 1]; ++k) {
                    const int32_t ac = b2a_acol[k];
                    if (stamp_A[ac] != st) { stamp_A[ac] = st; dirty_A.push_back(ac); }
                }
            }
        }
        for (int32_t ac : dirty_A) {
            double odd = 0.0;
            bool pflip = false;
            for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                const int32_t bc = a_mech_bcol[k];
                if (bc >= 0) {
                    double us = 0.0;
                    bool uf = false;
                    oriented_mix(
                        qB_0[bc], qB_1[bc],
                        a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U,
                        a_mech_eb1_small[k], a_mech_eb1_flip[k] != 0U,
                        us, uf
                    );
                    odd = parity_combine_oriented_step(odd, pflip, us, uf);
                } else {
                    odd = parity_combine_oriented_step(odd, pflip, a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U);
                }
            }
            const double ps_out = std::clamp(odd, 0.0, 0.5);
            pA_small[ac] = ps_out;
            pA_flip[ac] = (pflip && ps_out < 0.5) ? 1U : 0U;
        }
    }

    void map_qa_to_pb_sparse(const double* qA, double* pB, double q_thresh = 1e-7) {
        if (gB.n > 0) std::memcpy(pB, pb_sa0.data(), static_cast<std::size_t>(gB.n) * sizeof(double));
        const uint32_t st = next_stamp_B();
        dirty_B.clear();
        for (int32_t ac : coupled_cols_A) {
            if (qA[ac] > q_thresh) {
                for (int k = a2b_ptr[ac]; k < a2b_ptr[ac + 1]; ++k) {
                    const int32_t bc = a2b_bcol[k];
                    if (stamp_B[bc] != st) { stamp_B[bc] = st; dirty_B.push_back(bc); }
                }
            }
        }
        for (int32_t bc : dirty_B) {
            double odd = 0.0;
            bool pflip = false;
            for (int k = b_mech_ptr[bc]; k < b_mech_ptr[bc + 1]; ++k) {
                const int32_t ac = b_mech_acol[k];
                if (ac >= 0) {
                    double us = 0.0;
                    bool uf = false;
                    oriented_mix(
                        1.0 - qA[ac], qA[ac],
                        b_mech_ea0_small[k], b_mech_ea0_flip[k] != 0U,
                        b_mech_ea1_small[k], b_mech_ea1_flip[k] != 0U,
                        us, uf
                    );
                    odd = parity_combine_oriented_step(odd, pflip, us, uf);
                } else {
                    odd = parity_combine_oriented_step(odd, pflip, b_mech_ea0_small[k], b_mech_ea0_flip[k] != 0U);
                }
            }
            pB[bc] = parity_combine_finish(odd, pflip);
        }
    }

    struct MinimalStage0Out {
        int stage0_acc = 0;
        int b_conv = 0;
        int s0_bp_sweeps = 0;
        LogicalMask hat{};
        float stage0_margin = 0.0f;
        double wall_s = 0.0;
        std::vector<uint8_t> e_hat;
    };

    MinimalStage0Out stage0_minimal_screen(
        const uint8_t* sa, const uint8_t* sb,
        double m_screen = 1.5,
        int b_iters = 28, int a_iters = 20,
        int stall_limit = 6, int polish_iters = 3,
        float ms_scale = 0.875f,
        double l_ext_clip = 11.512925464970229,
        int require_b_conv = 0,
        int use_comp = 1,
        int return_error = 0
    ) {
        std::lock_guard<std::mutex> lock(mtx);
        MinimalStage0Out out;
        if (m_screen < 0.0) return out;
        const double t0 = now_sec();
        const int nA = gA.n;
        const int nL = gA.n_log_limbs;

        int init_b_rw = 0;
        if (use_comp != 0 && sb != nullptr) {
            for (int r = 0; r < gB.m; ++r) init_b_rw += sb[r] ? 1 : 0;
        }
        const bool sb_zero = (init_b_rw == 0);
        if (use_comp != 0 && !gB_all_le_half) {
            out.wall_s = now_sec() - t0;
            return out;
        }
        bool fallback_uncond_a = (use_comp == 0 || gB.m == 0);

        bool any_fixed_A = false;
        if (!compute_hard_fixed(sb, use_comp, s0_fixed_A, any_fixed_A)) {
            out.wall_s = now_sec() - t0;
            return out;
        }

        s0_dirty_A.clear();
        s0_dirty_B.clear();
        if (use_comp != 0 && sb_zero && gB.m > 0 && !gB_all_unit_determined) {
            auto [bc, bi] = gB.run_sp_f32(sb, nullptr, b_iters, 1.0f, false, qB_buf.data(), nullptr);
            out.s0_bp_sweeps += bi;
            out.b_conv = bc ? 1 : 0;
            const uint32_t st = next_stamp_A();
            for (int32_t bc_col : coupled_cols_B) {
                double qb = qB_buf[bc_col];
                if (b_fixed_buf[static_cast<std::size_t>(bc_col)] >= 0) {
                    qb = (b_fixed_buf[static_cast<std::size_t>(bc_col)] != 0) ? 1.0 : 0.0;
                }
                if (qb > 1e-7 || (bcol_has_zero_eb0[static_cast<std::size_t>(bc_col)] && qb > 0.0)) {
                    s0_qB[bc_col] = qb;
                    s0_dirty_B.push_back(bc_col);
                    for (int k = b2a_ptr[bc_col]; k < b2a_ptr[bc_col + 1]; ++k) {
                        const int32_t ac = b2a_acol[k];
                        if (stamp_A[ac] != st) { stamp_A[ac] = st; s0_dirty_A.push_back(ac); }
                    }
                }
            }
            for (int32_t ac : s0_dirty_A) {
                double odd = 0.0;
                bool pflip = false;
                for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                    const int32_t bc_col = a_mech_bcol[k];
                    if (bc_col >= 0) {
                        const double qb = s0_qB[bc_col];
                        double us = 0.0;
                        bool uf = false;
                        oriented_mix(
                            1.0 - qb, qb,
                            a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U,
                            a_mech_eb1_small[k], a_mech_eb1_flip[k] != 0U,
                            us, uf
                        );
                        odd = parity_combine_oriented_step(odd, pflip, us, uf);
                    } else {
                        odd = parity_combine_oriented_step(odd, pflip, a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U);
                    }
                }
                const double p_bp = std::clamp(odd, 1e-12, 0.5);
                const double l0 = std::log((1.0 - p_bp) / p_bp);
                s0_LA_f32[ac] = static_cast<float>(pflip ? -l0 : l0);
            }
        } else if (use_comp != 0 && !sb_zero && gB.m > 0) {
            if (b_iters <= 0) {
                out.b_conv = 0;
                fallback_uncond_a = true;
                if (require_b_conv != 0) {
                    out.wall_s = now_sec() - t0;
                    return out;
                }
            } else {
                auto bo = gB.run_nms_polish_f32(
                    sb, gB.L0_split.data(), b_iters, ms_scale, stall_limit, 0.0f, 0,
                    last_any_b_fixed ? b_fixed_buf.data() : nullptr
                );
                out.s0_bp_sweeps += bo.iters;
                out.b_conv = (bo.rw == 0) ? 1 : 0;
                if (bo.rw != 0 && require_b_conv != 0) {
                    out.wall_s = now_sec() - t0;
                    return out;
                }
                const double damp_b = (bo.rw == 0)
                    ? 1.0
                    : std::clamp(1.0 - 1.35 * static_cast<double>(bo.rw) / static_cast<double>(std::max(1, init_b_rw)), 0.0, 1.0);
                if (damp_b > 0.0) {
                    const uint32_t st = next_stamp_A();
                    for (int32_t bc : coupled_cols_B) {
                        const float lb = gB.post[bc];
                        if (__builtin_expect(lb < 16.0f || bcol_has_zero_eb0[static_cast<std::size_t>(bc)], 0)) {
                            const double l0 = static_cast<double>(gB.L0_split[bc]);
                            const double le = damp_b * std::clamp(l0 - static_cast<double>(lb), -l_ext_clip, l_ext_clip);
                            const double qb = clamp_p64(sigmoid_x64(-l0 + le));
                            if (qb > 1e-7 || (bcol_has_zero_eb0[static_cast<std::size_t>(bc)] && qb > 0.0)) {
                                s0_qB[bc] = qb;
                                s0_dirty_B.push_back(bc);
                                for (int k = b2a_ptr[bc]; k < b2a_ptr[bc + 1]; ++k) {
                                    const int32_t ac = b2a_acol[k];
                                    if (stamp_A[ac] != st) { stamp_A[ac] = st; s0_dirty_A.push_back(ac); }
                                }
                            }
                        }
                    }
                    for (int32_t bc : coupled_cols_B) {
                        if (b_fixed_buf[static_cast<std::size_t>(bc)] >= 0) {
                            const double qb = (b_fixed_buf[static_cast<std::size_t>(bc)] != 0) ? 1.0 : 0.0;
                            if (s0_qB[bc] != qb) {
                                if (s0_qB[bc] == 0.0) s0_dirty_B.push_back(bc);
                                s0_qB[bc] = qb;
                                for (int k = b2a_ptr[bc]; k < b2a_ptr[bc + 1]; ++k) {
                                    const int32_t ac = b2a_acol[k];
                                    if (stamp_A[ac] != st) { stamp_A[ac] = st; s0_dirty_A.push_back(ac); }
                                }
                            }
                        }
                    }
                    for (int32_t ac : s0_dirty_A) {
                        double odd = 0.0;
                        bool pflip = false;
                        for (int k = a_mech_ptr[ac]; k < a_mech_ptr[ac + 1]; ++k) {
                            const int32_t bc = a_mech_bcol[k];
                            if (bc >= 0) {
                                const double qb = s0_qB[bc];
                                double us = 0.0;
                                bool uf = false;
                                oriented_mix(
                                    1.0 - qb, qb,
                                    a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U,
                                    a_mech_eb1_small[k], a_mech_eb1_flip[k] != 0U,
                                    us, uf
                                );
                                odd = parity_combine_oriented_step(odd, pflip, us, uf);
                            } else {
                                odd = parity_combine_oriented_step(odd, pflip, a_mech_eb0_small[k], a_mech_eb0_flip[k] != 0U);
                            }
                        }
                        const double p_bp = std::clamp(odd, 1e-12, 0.5);
                        const double l0 = std::log((1.0 - p_bp) / p_bp);
                        s0_LA_f32[ac] = static_cast<float>(pflip ? -l0 : l0);
                    }
                } else {
                    // When B-sector NMS made <26% progress (damp_b == 0), do not pretend s_B == 0.
                    fallback_uncond_a = true;
                }
            }
        } else {
            out.b_conv = 1;
        }

        if (a_iters > 0) {
            const float m_req = static_cast<float>(m_screen);
            const float* la_in = fallback_uncond_a ? gA.L0_split.data() : s0_LA_f32.data();
            auto ao = gA.run_nms_polish_f32(
                sa, la_in, a_iters, ms_scale, stall_limit, m_req, polish_iters,
                any_fixed_A ? s0_fixed_A.data() : nullptr
            );
            out.s0_bp_sweeps += ao.iters;
            out.stage0_margin = ao.min_abs_post;
            if (ao.rw == 0 && ao.min_abs_post >= m_req) {
                const uint8_t* hp = gA.hard.data();
                if (return_error != 0) {
                    out.e_hat.assign(hp, hp + nA);
                }
                for (int j = 0; j < nA; ++j) {
                    if (hp[j]) {
                        const uint64_t* ol = gA.obs_limbs.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nL);
                        for (int l = 0; l < nL; ++l) out.hat[static_cast<std::size_t>(l)] ^= ol[l];
                    }
                }
                for (int32_t ac : s0_dirty_A) s0_LA_f32[ac] = LA_sb0_f32[ac];
                for (int32_t bc : s0_dirty_B) s0_qB[bc] = 0.0;
                out.stage0_acc = 1;
                out.wall_s = now_sec() - t0;
                return out;
            }
        }

        for (int32_t ac : s0_dirty_A) s0_LA_f32[ac] = LA_sb0_f32[ac];
        for (int32_t bc : s0_dirty_B) s0_qB[bc] = 0.0;
        out.wall_s = now_sec() - t0;
        return out;
    }

    struct MinimalCondOut {
        int b_conv = 0;
        int a_iters = 0;
        int b_iters = 0;
        int s1_bp_sweeps = 0;
        int s1_nonzero = 0;
        int sb_inconsistent = 0;
        float min_l0 = 0.0f;
        LogicalMask off{};
        double wall_s = 0.0;
        std::vector<double> p1;
        std::vector<uint8_t> s1;
        std::vector<uint8_t> flip;
    };

    // mode=0: true marginal (-XZ, ignores s_B); mode=1: 1W (s_B -> p_A); mode=2: E2W (s_A -> s_B -> p_A)
    MinimalCondOut condition_minimal(
        const uint8_t* sa, const uint8_t* sb,
        int mode = 2, int iters = 20, float rho = 1.0f,
        double l_ext_clip = 11.512925464970229, double q_thresh = 1e-7,
        int return_flip = 0
    ) {
        std::lock_guard<std::mutex> lock(mtx);
        const double t0 = now_sec();
        MinimalCondOut out;
        const int nA = gA.n, mA = gA.m, nB = gB.n, nL = gA.n_log_limbs;

        bool any_fixed_A = false;
        if (!compute_hard_fixed(sb, (mode != 0) ? 1 : 0, cond_fixed_A, any_fixed_A)) {
            out.sb_inconsistent = 1;
            out.p1.assign(static_cast<std::size_t>(nA), 0.0);
            out.s1.assign(sa, sa + mA);
            if (return_flip != 0) out.flip.assign(static_cast<std::size_t>(nA), 0U);
            out.wall_s = now_sec() - t0;
            return out;
        }

        bool sb_zero = true;
        if (sb != nullptr) {
            for (int r = 0; r < gB.m; ++r) {
                if (sb[r]) { sb_zero = false; break; }
            }
        }
        bool sa_zero = true;
        for (int r = 0; r < mA; ++r) {
            if (sa[r]) { sa_zero = false; break; }
        }

        if (mode == 0 || gB.m == 0) {
            if (nA > 0) {
                std::memcpy(pA_small_buf.data(), gA.priors_small.data(), static_cast<std::size_t>(nA) * sizeof(double));
                std::memcpy(pA_flip_buf.data(), gA.priors_flip.data(), static_cast<std::size_t>(nA) * sizeof(uint8_t));
            }
            out.b_conv = 1;
        } else if (sb_zero && gB_all_unit_determined) {
            if (nA > 0) {
                std::memcpy(pA_small_buf.data(), pa_sb0_small.data(), static_cast<std::size_t>(nA) * sizeof(double));
                std::memcpy(pA_flip_buf.data(), pa_sb0_flip.data(), static_cast<std::size_t>(nA) * sizeof(uint8_t));
            }
            out.b_conv = 1;
        } else if (mode == 1 || sa_zero) {
            auto [bc, bi] = gB.run_sp_f32(sb, nullptr, iters, rho, true, qB_buf.data(), nullptr);
            out.b_conv = bc ? 1 : 0;
            out.b_iters = bi;
            out.s1_bp_sweeps = bi;
            for (int j = 0; j < nB; ++j) {
                if (b_fixed_buf[static_cast<std::size_t>(j)] >= 0) {
                    const bool forced = (b_fixed_buf[static_cast<std::size_t>(j)] != 0);
                    qB_1_buf[j] = forced ? 1.0 : 0.0;
                    qB_0_buf[j] = forced ? 0.0 : 1.0;
                } else {
                    qB_1_buf[j] = qB_buf[j];
                    qB_0_buf[j] = 1.0 - qB_buf[j];
                }
            }
            map_qb_to_pa_sparse(qB_0_buf.data(), qB_1_buf.data(), pA_small_buf.data(), pA_flip_buf.data(), q_thresh);
        } else {
            auto [ac, ai] = gA.run_sp_f32(sa, nullptr, iters, rho, true, qA_buf.data(), nullptr);
            (void)ac;
            out.a_iters = ai;
            map_qa_to_pb_sparse(qA_buf.data(), pB_buf.data(), q_thresh);
            auto [bc, bi] = gB.run_sp_f32(sb, pB_buf.data(), iters, rho, true, nullptr, LextB_buf.data());
            out.b_conv = bc ? 1 : 0;
            out.b_iters = bi;
            out.s1_bp_sweeps = ai + bi;
            for (int j = 0; j < nB; ++j) {
                if (b_fixed_buf[static_cast<std::size_t>(j)] >= 0) {
                    const bool forced = (b_fixed_buf[static_cast<std::size_t>(j)] != 0);
                    qB_1_buf[j] = forced ? 1.0 : 0.0;
                    qB_0_buf[j] = forced ? 0.0 : 1.0;
                } else {
                    const double le = std::clamp(LextB_buf[j], -l_ext_clip, l_ext_clip);
                    const double l_raw = -static_cast<double>(gB.L0_split[j]);
                    const double qb = clamp_p64(sigmoid_x64(l_raw + le));
                    qB_1_buf[j] = qb;
                    qB_0_buf[j] = 1.0 - qb;
                }
            }
            map_qb_to_pa_sparse(qB_0_buf.data(), qB_1_buf.data(), pA_small_buf.data(), pA_flip_buf.data(), q_thresh);
        }

        out.p1.resize(static_cast<std::size_t>(nA));
        out.s1.assign(sa, sa + mA);
        if (return_flip != 0) out.flip.assign(static_cast<std::size_t>(nA), 0U);
        const int32_t* cp = gA.col_ptr.data();
        const int32_t* cr = gA.col_row.data();
        float min_l0 = std::numeric_limits<float>::infinity();
        for (int j = 0; j < nA; ++j) {
            double pc;
            uint8_t fl;
            if (any_fixed_A && cond_fixed_A[static_cast<std::size_t>(j)] >= 0) {
                pc = 0.0;
                fl = (cond_fixed_A[static_cast<std::size_t>(j)] != 0) ? 1U : 0U;
            } else {
                pc = clamp_prob_safe(pA_small_buf[j], 1e-300, 0.5);
                fl = pA_flip_buf[j];
            }
            if (return_flip != 0) out.flip[static_cast<std::size_t>(j)] = fl;
            if (__builtin_expect(fl == 0U && pc > 0.0 && pc == pa_sb0_small[j] && pa_sb0_flip[j] == 0U, 1)) {
                const float l0 = LA_sb0_f32[j];
                if (l0 < min_l0) min_l0 = l0;
            } else {
                if (__builtin_expect(fl != 0U, 0)) {
                    const uint64_t* ol = gA.obs_limbs.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nL);
                    for (int l = 0; l < nL; ++l) out.off[static_cast<std::size_t>(l)] ^= ol[l];
                    for (int ce = cp[j]; ce < cp[j + 1]; ++ce) out.s1[cr[ce]] ^= 1U;
                }
                if (pc > 0.0) {
                    const double p_bp = clamp_p64(pc);
                    const float l0 = static_cast<float>(std::log((1.0 - p_bp) / p_bp));
                    if (l0 < min_l0) min_l0 = l0;
                }
            }
            out.p1[j] = pc;
        }
        int nz = 0;
        for (int r = 0; r < mA; ++r) nz += out.s1[r];
        out.s1_nonzero = nz;
        out.min_l0 = min_l0;
        out.wall_s = now_sec() - t0;
        return out;
    }

    // Thread-safe exact GF(2) check of helper feasibility and whether s_B
    // deterministically fixes any target column (via unit checks, forced coupled rules,
    // or fixed p_B in {0, 1} columns). Returns {feasible, any_fixed_A}.
    std::pair<bool, bool> check_helper_constraints(const uint8_t* sb) {
        std::lock_guard<std::mutex> lock(mtx);
        if (gB.m == 0) return {true, false};
        if (null_rules_B.empty() && unit_checks_B.empty() && !gB_has_zero_prior && forced_coupled_rules_B.empty()) {
            return {true, false};
        }
        bool any_fixed_A = false;
        const bool ok = compute_hard_fixed(sb, 1, cond_fixed_A, any_fixed_A);
        if (!ok) return {false, false};
        return {true, any_fixed_A};
    }

    // Thread-safe exact oriented one-way B->A mapping for ComplementaryConditioner.
    // Returns false if s_B is inconsistent with D_B under exact GF(2) helper constraints
    // (including empty helper rows with nonzero syndrome), setting out_small/out_flip to 0.
    bool map_one_way_oriented(
        const uint8_t* sb,
        const double* qb_in,
        std::vector<double>& out_small,
        std::vector<uint8_t>& out_flip
    ) {
        std::lock_guard<std::mutex> lock(mtx);
        const int nA = gA.n, nB = gB.n;
        out_small.resize(static_cast<std::size_t>(nA));
        out_flip.resize(static_cast<std::size_t>(nA));

        bool any_fixed_A = false;
        if (!compute_hard_fixed(sb, 1, cond_fixed_A, any_fixed_A)) {
            std::fill(out_small.begin(), out_small.end(), 0.0);
            std::fill(out_flip.begin(), out_flip.end(), static_cast<uint8_t>(0U));
            return false;
        }
        if (nA == 0) return true;

        if (gB.m == 0 || nB == 0) {
            std::memcpy(out_small.data(), gA.priors_small.data(), static_cast<std::size_t>(nA) * sizeof(double));
            std::memcpy(out_flip.data(), gA.priors_flip.data(), static_cast<std::size_t>(nA) * sizeof(uint8_t));
            return true;
        }
        bool sb_zero = true;
        if (sb != nullptr) {
            for (int r = 0; r < gB.m; ++r) {
                if (sb[r]) { sb_zero = false; break; }
            }
        }
        if (qb_in == nullptr && sb_zero && gB_all_unit_determined) {
            std::memcpy(out_small.data(), pa_sb0_small.data(), static_cast<std::size_t>(nA) * sizeof(double));
            std::memcpy(out_flip.data(), pa_sb0_flip.data(), static_cast<std::size_t>(nA) * sizeof(uint8_t));
            return true;
        }
        if (qb_in != nullptr) {
            for (int j = 0; j < nB; ++j) {
                const double q1 = std::clamp(qb_in[j], 0.0, 1.0);
                qB_1_buf[j] = q1;
                qB_0_buf[j] = 1.0 - q1;
            }
        } else {
            for (int j = 0; j < nB; ++j) {
                qB_1_buf[j] = 0.0;
                qB_0_buf[j] = 1.0;
            }
        }
        for (int j = 0; j < nB; ++j) {
            if (b_fixed_buf[static_cast<std::size_t>(j)] >= 0) {
                const bool forced = (b_fixed_buf[static_cast<std::size_t>(j)] != 0);
                qB_1_buf[j] = forced ? 1.0 : 0.0;
                qB_0_buf[j] = forced ? 0.0 : 1.0;
            }
        }
        map_qb_to_pa_sparse(qB_0_buf.data(), qB_1_buf.data(), out_small.data(), out_flip.data(), 0.0);
        if (any_fixed_A) {
            for (int j = 0; j < nA; ++j) {
                if (cond_fixed_A[static_cast<std::size_t>(j)] >= 0) {
                    out_small[static_cast<std::size_t>(j)] = 0.0;
                    out_flip[static_cast<std::size_t>(j)] = (cond_fixed_A[static_cast<std::size_t>(j)] != 0) ? 1U : 0U;
                }
            }
        }
        return true;
    }
};

constexpr const char* kSimpE2WCapName = "GFV2SimpleE2WEngine";

inline void destroy_simple_e2w(PyObject* cap) {
    delete static_cast<SimpleE2WEngine*>(PyCapsule_GetPointer(cap, kSimpE2WCapName));
}
inline SimpleE2WEngine* simple_e2w_from_capsule(PyObject* cap) {
    auto* e = static_cast<SimpleE2WEngine*>(PyCapsule_GetPointer(cap, kSimpE2WCapName));
    if (!e) throw std::invalid_argument("Invalid SimpleE2WEngine capsule");
    return e;
}

// ============================================================================
// 3. Stage 2: Deterministic Damped Sum-Product Cavity Extraction (Read-Only BP)
// ============================================================================

struct MinimalCavityOut {
    int init_conv = 0;
    int sweeps_run = 0;
    int best_rw = 1000000;
    int n_blocks_clean = 0;
    int n_blocks_total = 0;
    double bp_s = 0.0;
    std::vector<float> cav_ext;
};

inline void extract_untilted_cavity_A(
    const KikuchiPlan& plan,
    const FastBP& bp,
    const unsigned char* syn_ptr,
    const double* phys_p,
    int init_iters,
    float sp_rho,
    float clip_conv,
    float clip_patch,
    MinimalCavityOut& out,
    bool exclude_block_msgs = true
) {
    const double t0 = now_sec();
    const int n = bp.n, m = bp.m, nnz = static_cast<int>(bp.columns.size());
    const int n_blk = plan.n_blocks, total_occ = plan.total_occ;
    const float rho_use = std::clamp(sp_rho, 0.1f, 1.0f);

    out = MinimalCavityOut{};
    out.n_blocks_total = n_blk;
    out.best_rw = m + 1;

    if (m == 0 || n == 0) {
        out.init_conv = 1;
        out.best_rw = 0;
        out.n_blocks_clean = n_blk;
        out.cav_ext.assign(static_cast<std::size_t>(total_occ), 0.0f);
        out.bp_s = now_sec() - t0;
        return;
    }

    std::vector<float> base_llr(static_cast<std::size_t>(n));
    std::vector<std::uint8_t> is_forbid(static_cast<std::size_t>(n), 0U);
    constexpr float kForbidLlr = 1e15f;
    for (int j = 0; j < n; ++j) {
        if (phys_p[j] <= 0.0) {
            is_forbid[static_cast<std::size_t>(j)] = 1U;
            base_llr[static_cast<std::size_t>(j)] = kForbidLlr;
        } else {
            const double pp = clamp_prob_safe(phys_p[j], 1e-15, 1.0 - 1e-15);
            base_llr[static_cast<std::size_t>(j)] = static_cast<float>(std::log((1.0 - pp) / pp));
        }
    }

    const int* csr_starts = bp.starts.data();
    const int* csr_cols = bp.columns.data();
    const int* csc_starts = bp.cstarts.data();
    const int* csc_rows = bp.col_rows.data();

    std::vector<float> init_c_csr(static_cast<std::size_t>(nnz), 0.0f), init_post = base_llr;
    std::vector<std::uint8_t> init_dec(static_cast<std::size_t>(n), 0U), init_unsat(static_cast<std::size_t>(m), 0U);
    int init_rw = 0;
    for (int r = 0; r < m; ++r) {
        init_unsat[static_cast<std::size_t>(r)] = syn_ptr[r] ? 1U : 0U;
        init_rw += init_unsat[static_cast<std::size_t>(r)];
    }
    for (int j = 0; j < n; ++j) {
        if (init_post[static_cast<std::size_t>(j)] <= 0.0f) {
            init_dec[static_cast<std::size_t>(j)] = 1U;
            for (int k = csc_starts[j]; k < csc_starts[j + 1]; ++k) {
                const int rr = csc_rows[k];
                init_unsat[static_cast<std::size_t>(rr)] ^= 1U;
                init_rw += init_unsat[static_cast<std::size_t>(rr)] ? 1 : -1;
            }
        }
    }

    if (init_rw == 0 || init_iters <= 0) {
        out.init_conv = (init_rw == 0) ? 1 : 0;
        out.best_rw = init_rw;
        out.n_blocks_clean = (init_rw == 0) ? n_blk : 0;
        out.cav_ext.assign(static_cast<std::size_t>(total_occ), 0.0f);
        out.bp_s = now_sec() - t0;
        return;
    }

    std::vector<float> bank_cav(static_cast<std::size_t>(total_occ), 0.0f), ext_buf(static_cast<std::size_t>(n), 0.0f);
    std::vector<int> best_rw1(static_cast<std::size_t>(n_blk), m + 1), best_rwg(static_cast<std::size_t>(n_blk), m + 1);
    std::vector<double> best_lwt(static_cast<std::size_t>(n_blk), 1e30);
    std::vector<std::uint8_t> blk_cov(static_cast<std::size_t>(n_blk), 0U);
    int n_cov = 0;

    auto update_bank = [&](const std::uint8_t* unsat_p, const std::uint8_t* dec_p,
                           const float* post_p, const float* c_arr, int rw_g) {
        for (int j = 0; j < n; ++j) ext_buf[static_cast<std::size_t>(j)] = post_p[j] - base_llr[static_cast<std::size_t>(j)];
        const float clip = (rw_g == 0) ? clip_conv : clip_patch;
        for (int b = 0; b < n_blk; ++b) {
            if (blk_cov[static_cast<std::size_t>(b)] && rw_g > 0) continue;
            int rw1 = 0;
            for (int ri = plan.blk_nbr_off[static_cast<std::size_t>(b)];
                 ri < plan.blk_nbr_off[static_cast<std::size_t>(b + 1)]; ++ri) {
                rw1 += unsat_p[plan.blk_nbr_rows[static_cast<std::size_t>(ri)]];
            }
            if (rw1 > best_rw1[static_cast<std::size_t>(b)]) continue;
            const int ob = plan.blk_occ_off[static_cast<std::size_t>(b)];
            const int oe = plan.blk_occ_off[static_cast<std::size_t>(b + 1)];
            double lwt = 0.0;
            for (int oi = ob; oi < oe; ++oi) {
                const int col = plan.occs[static_cast<std::size_t>(oi)].orig_col;
                if (dec_p[col]) lwt += static_cast<double>(base_llr[static_cast<std::size_t>(col)]);
            }
            const bool better = (rw1 < best_rw1[static_cast<std::size_t>(b)]) ||
                                (rw1 == best_rw1[static_cast<std::size_t>(b)] &&
                                 (rw_g < best_rwg[static_cast<std::size_t>(b)] ||
                                  (rw_g == best_rwg[static_cast<std::size_t>(b)] && lwt < best_lwt[static_cast<std::size_t>(b)] - 1e-4)));
            if (!better) continue;
            best_rw1[static_cast<std::size_t>(b)] = rw1;
            best_rwg[static_cast<std::size_t>(b)] = rw_g;
            best_lwt[static_cast<std::size_t>(b)] = lwt;
            if (rw1 == 0 && !blk_cov[static_cast<std::size_t>(b)]) { blk_cov[static_cast<std::size_t>(b)] = 1U; ++n_cov; }
            for (int oi = ob; oi < oe; ++oi) {
                const KikuchiBlkOcc& bo = plan.occs[static_cast<std::size_t>(oi)];
                float sc = 0.0f;
                if (exclude_block_msgs) {
                    for (int ei = 0; ei < static_cast<int>(bo.n_edges); ++ei) {
                        const int eid = bo.bp_edges[static_cast<std::size_t>(ei)];
                        if (eid >= 0) sc += c_arr[eid];
                    }
                }
                bank_cav[static_cast<std::size_t>(oi)] = std::clamp(ext_buf[static_cast<std::size_t>(bo.orig_col)] - sc, -clip, clip);
            }
        }
    };

    int max_deg = 0;
    for (int r = 0; r < m; ++r) max_deg = std::max(max_deg, csr_starts[r + 1] - csr_starts[r]);
    std::vector<float> vr_buf(static_cast<std::size_t>(max_deg + 8)), th_buf(static_cast<std::size_t>(max_deg + 8));
    std::vector<float> pf_buf(static_cast<std::size_t>(max_deg + 8)), sf_buf(static_cast<std::size_t>(max_deg + 8));
    std::vector<float> pb_buf(static_cast<std::size_t>(max_deg + 8));
    float* cp0 = init_c_csr.data();
    float* pp0 = init_post.data();
    std::uint8_t* dp0 = init_dec.data();
    std::uint8_t* up0 = init_unsat.data();
    float* vr = vr_buf.data();
    float* th = th_buf.data();
    float* pf = pf_buf.data();
    float* sf = sf_buf.data();
    float* pb = pb_buf.data();

    for (int it = 1; it <= init_iters; ++it) {
        ++out.sweeps_run;
        for (int r = 0; r < m; ++r) {
            const int s = csr_starts[r], t = csr_starts[r + 1], deg = t - s;
            if (deg <= 0) continue;
            const float sign = syn_ptr[r] ? -1.0f : 1.0f;
            for (int k = 0; k < deg; ++k) {
                const int e = s + k;
                const int col = csr_cols[e];
                vr[k] = is_forbid[static_cast<std::size_t>(col)] ? kForbidLlr : (pp0[col] - cp0[e]);
            }
            int k = 0;
#if GF_V2_NEON
            for (; k + 4 <= deg; k += 4) vst1q_f32(th + k, fast_tanh_half_x4(vld1q_f32(vr + k)));
#endif
            for (; k < deg; ++k) th[k] = fast_tanh_half_f32(vr[k]);
            pf[0] = 1.0f;
            for (int i = 0; i < deg; ++i) pf[i + 1] = pf[i] * th[i];
            sf[deg] = 1.0f;
            for (int i = deg - 1; i >= 0; --i) sf[i] = sf[i + 1] * th[i];
            k = 0;
#if GF_V2_NEON
            const float32x4_t vsgn = vdupq_n_f32(sign);
            for (; k + 4 <= deg; k += 4) {
                const float32x4_t p4 = vmulq_f32(vsgn, vmulq_f32(vld1q_f32(pf + k), vld1q_f32(sf + k + 1)));
                vst1q_f32(pb + k, fast_2atanh_x4(p4));
            }
#endif
            for (; k < deg; ++k) pb[k] = fast_2atanh_f32(sign * pf[k] * sf[k + 1]);
            for (int i = 0; i < deg; ++i) {
                const int e = s + i, col = csr_cols[e];
                if (is_forbid[static_cast<std::size_t>(col)]) continue;
                const float oc = cp0[e];
                const float nc = oc + rho_use * (pb[i] - oc);
                cp0[e] = nc;
                const float np = pp0[col] + (nc - oc);
                pp0[col] = np;
                const std::uint8_t nn = static_cast<std::uint8_t>(np <= 0.0f);
                if (__builtin_expect(nn != dp0[col], 0)) {
                    dp0[col] = nn;
                    for (int q = csc_starts[col]; q < csc_starts[col + 1]; ++q) {
                        const int rr = csc_rows[q];
                        const std::uint8_t ns = up0[rr] ^ 1U;
                        up0[rr] = ns;
                        init_rw += ns ? 1 : -1;
                    }
                }
            }
            if (__builtin_expect(init_rw == 0, 0)) break;
        }

        if (init_rw == 0) {
            out.init_conv = 1;
            out.best_rw = 0;
            out.n_blocks_clean = n_blk;
            for (int j = 0; j < n; ++j) ext_buf[static_cast<std::size_t>(j)] = pp0[j] - base_llr[static_cast<std::size_t>(j)];
            out.cav_ext.resize(static_cast<std::size_t>(total_occ));
            for (int oi = 0; oi < total_occ; ++oi) {
                const KikuchiBlkOcc& bo = plan.occs[static_cast<std::size_t>(oi)];
                float sc = 0.0f;
                if (exclude_block_msgs) {
                    for (int ei = 0; ei < static_cast<int>(bo.n_edges); ++ei) {
                        const int eid = bo.bp_edges[static_cast<std::size_t>(ei)];
                        if (eid >= 0) sc += cp0[eid];
                    }
                }
                out.cav_ext[static_cast<std::size_t>(oi)] = std::clamp(ext_buf[static_cast<std::size_t>(bo.orig_col)] - sc, -clip_conv, clip_conv);
            }
            out.bp_s = now_sec() - t0;
            return;
        }

        if (init_rw < out.best_rw) {
            out.best_rw = init_rw;
            update_bank(up0, dp0, pp0, cp0, init_rw);
        } else if (it == init_iters || (it >= 8 && (it % 4) == 0 && n_cov < n_blk)) {
            update_bank(up0, dp0, pp0, cp0, init_rw);
        }
    }

    out.n_blocks_clean = n_cov;
    out.cav_ext = std::move(bank_cav);
    out.bp_s = now_sec() - t0;
}

// ============================================================================
// 4. Stage 2->3 Lookahead Table Preparation & Pure-Mass DP (Read-Only Model!)
// ============================================================================

struct DualShotDataF32 {
    std::vector<double> col_no_error_log_const;
    std::vector<double> col_toggle_logodds;
    std::vector<float> logp_tables;
    std::vector<std::uint64_t> reach_tabs;
    std::vector<std::uint8_t> touch_unopen_syn, touch_open_syn;
    double root_plo = 0.0;
    bool root_reachable = true;
};

struct DPTelemetry {
    std::uint64_t transition_evals = 0ULL;
    std::uint64_t total_post_states = 0ULL;
    std::uint32_t processed_cols = 0U;
    std::uint32_t max_post_states = 0U;
    std::uint32_t max_after_delta = 0U;
    std::uint32_t cap_cols = 0U;
    double wall_s = 0.0;
};

struct DPWorkspaceV2 {
    std::vector<std::uint64_t> pair_slots;
    std::vector<double> tmp_plm0, tmp_plo0, tmp_plo1, tmp_sc0, tmp_sc1;
    std::vector<std::uint8_t> tmp_ok0, tmp_ok1;
    std::vector<double> tmp_br0;
    std::vector<std::uint32_t> tmp_dag0;
    std::vector<std::uint32_t> surv0, surv1;
    std::vector<double> comb_scores;
    std::vector<std::uint32_t> comb_ids, comb_crit, comb_surv;
    std::vector<std::uint8_t> comb_bins;
};

inline void prepare_cav_shot_v2(
    const KikuchiPlan& plan,
    const NativeModel& model,
    const double* phys_p,
    const unsigned char* syn_bytes,
    const std::vector<float>& cav_ext,
    double beta,
    double q_max,
    double q_min_mult,
    DualShotDataF32& sd,
    std::vector<float>* q_out_opt = nullptr
) {
    const std::size_t n_cols = model.columns.size();
    const int n_orig = plan.n_orig;

    // Store per-shot physical weights in `sd` (never mutate `model`!)
    sd.col_no_error_log_const.resize(n_cols);
    sd.col_toggle_logodds.resize(n_cols);
    for (std::size_t t = 0; t < n_cols; ++t) {
        const int orig = model.columns[t].original_column_index;
        const double raw_p = phys_p[orig];
        if (raw_p <= 0.0) {
            sd.col_no_error_log_const[t] = 0.0;
            sd.col_toggle_logodds[t] = -std::numeric_limits<double>::infinity();
        } else {
            const double pp = clamp_prob_safe(raw_p, 1e-300, max_phys_prob());
            sd.col_no_error_log_const[t] = std::log1p(-pp);
            sd.col_toggle_logodds[t] = std::log(pp) - std::log1p(-pp);
        }
    }

    std::vector<float> prior_llr(static_cast<std::size_t>(n_orig));
    std::vector<float> q_lo_arr(static_cast<std::size_t>(n_orig));
    std::vector<float> q_hi_arr(static_cast<std::size_t>(n_orig));
    for (int j = 0; j < n_orig; ++j) {
        const double pp = clamp_prob_safe(phys_p[j], 1e-15, 1.0 - 1e-15);
        const double p_min = std::min(pp, 1.0 - pp);
        prior_llr[static_cast<std::size_t>(j)] = static_cast<float>(std::log((1.0 - pp) / pp));
        q_lo_arr[static_cast<std::size_t>(j)] = static_cast<float>(std::max(1e-12, p_min * q_min_mult));
        q_hi_arr[static_cast<std::size_t>(j)] = static_cast<float>((q_max >= 1.0) ? (1.0 - p_min) : std::min(1.0 - p_min, q_max));
        if (q_hi_arr[static_cast<std::size_t>(j)] < q_lo_arr[static_cast<std::size_t>(j)]) {
            q_hi_arr[static_cast<std::size_t>(j)] = q_lo_arr[static_cast<std::size_t>(j)];
        }
    }

    if (q_out_opt) q_out_opt->assign(static_cast<std::size_t>(plan.total_occ), 0.0f);
    sd.logp_tables.resize(static_cast<std::size_t>(plan.total_logp_entries));
    sd.reach_tabs.resize(static_cast<std::size_t>(plan.total_tables));
    sd.root_plo = 0.0; sd.root_reachable = true;

    const float beta_f = static_cast<float>(beta);
    alignas(16) float P[16], nP[16];
    for (int b = 0; b < plan.n_blocks; ++b) {
        const int B = plan.blk_size[static_cast<std::size_t>(b)], S = 1 << B;
        const int o_beg = plan.blk_occ_off[static_cast<std::size_t>(b)];
        const int o_end = plan.blk_occ_off[static_cast<std::size_t>(b + 1)];
        const int L = o_end - o_beg;
        const int base = plan.blk_table_base[static_cast<std::size_t>(b)];
        const int lbase = plan.blk_logp_base[static_cast<std::size_t>(b)];

        for (int s = 0; s < S; ++s) P[s] = (s == 0) ? 1.0f : 0.0f;
        std::uint64_t reach = 1ULL;
        {
            float* dst = sd.logp_tables.data() + static_cast<std::size_t>(lbase + L * S);
            sd.reach_tabs[static_cast<std::size_t>(base + L)] = reach;
            dst[0] = 0.0f;
            for (int s = 1; s < S; ++s) dst[s] = -690.7755f;
        }

#if GF_V2_NEON
        if (B == 4) {
            float32x4_t p0 = vld1q_f32(P+0), p1 = vld1q_f32(P+4), p2 = vld1q_f32(P+8), p3 = vld1q_f32(P+12);
            for (int k = L - 1; k >= 0; --k) {
                const int oi = o_beg + k; const KikuchiBlkOcc& bo = plan.occs[static_cast<std::size_t>(oi)]; const int orig = bo.orig_col;
                if (phys_p[orig] <= 0.0) {
                    if (q_out_opt) (*q_out_opt)[static_cast<std::size_t>(oi)] = 0.0f;
                    sd.reach_tabs[static_cast<std::size_t>(base + k)] = reach;
                    neon_store_log16(sd.logp_tables.data() + static_cast<std::size_t>(lbase + k * 16), p0, p1, p2, p3, reach);
                    continue;
                }
                const float lc = prior_llr[static_cast<std::size_t>(orig)] + beta_f * cav_ext[static_cast<std::size_t>(oi)];
                float q = (lc >= 0.0f) ? (fast_exp_neg_f32(lc) / (1.0f + fast_exp_neg_f32(lc))) : (1.0f / (1.0f + fast_exp_neg_f32(-lc)));
                const float ql = q_lo_arr[static_cast<std::size_t>(orig)], qh = q_hi_arr[static_cast<std::size_t>(orig)];
                q = (q < ql) ? ql : ((q > qh) ? qh : q);
                if (q_out_opt) (*q_out_opt)[static_cast<std::size_t>(oi)] = q;
                const std::uint8_t msk = bo.tog_mask;
                neon_convolve16(p0, p1, p2, p3, 1.0f - q, q, msk);
                if (reach != 0xFFFFULL) {
                    std::uint64_t nr = reach, rem = reach;
                    while (rem) { const int s = __builtin_ctzll(rem); nr |= (1ULL << (s ^ msk)); rem &= rem - 1ULL; }
                    reach = nr;
                }
                sd.reach_tabs[static_cast<std::size_t>(base + k)] = reach;
                neon_store_log16(sd.logp_tables.data() + static_cast<std::size_t>(lbase + k * 16), p0, p1, p2, p3, reach);
            }
        } else
#endif
        {
            for (int k = L - 1; k >= 0; --k) {
                const int oi = o_beg + k; const KikuchiBlkOcc& bo = plan.occs[static_cast<std::size_t>(oi)]; const int orig = bo.orig_col;
                if (phys_p[orig] <= 0.0) {
                    if (q_out_opt) (*q_out_opt)[static_cast<std::size_t>(oi)] = 0.0f;
                    float* dst = sd.logp_tables.data() + static_cast<std::size_t>(lbase + k * S);
                    sd.reach_tabs[static_cast<std::size_t>(base + k)] = reach;
                    for (int s = 0; s < S; ++s) { dst[s] = (((reach >> s) & 1ULL) && P[s] > 1e-35f) ? fast_log_f32(P[s]) : -690.7755f; }
                    continue;
                }
                const float lc = prior_llr[static_cast<std::size_t>(orig)] + beta_f * cav_ext[static_cast<std::size_t>(oi)];
                float q = (lc >= 0.0f) ? (fast_exp_neg_f32(lc) / (1.0f + fast_exp_neg_f32(lc))) : (1.0f / (1.0f + fast_exp_neg_f32(-lc)));
                const float ql = q_lo_arr[static_cast<std::size_t>(orig)], qh = q_hi_arr[static_cast<std::size_t>(orig)];
                q = (q < ql) ? ql : ((q > qh) ? qh : q);
                if (q_out_opt) (*q_out_opt)[static_cast<std::size_t>(oi)] = q;
                const float omq = 1.0f - q; const std::uint8_t msk = bo.tog_mask;
                std::uint64_t nreach = reach;
                for (int s = 0; s < S; ++s) { nP[s] = omq * P[s] + q * P[s ^ msk]; if ((reach >> s) & 1ULL) nreach |= (1ULL << (s ^ msk)); }
                reach = nreach;
                float* dst = sd.logp_tables.data() + static_cast<std::size_t>(lbase + k * S);
                sd.reach_tabs[static_cast<std::size_t>(base + k)] = reach;
                for (int s = 0; s < S; ++s) { P[s] = nP[s]; dst[s] = (((reach >> s) & 1ULL) && P[s] > 1e-35f) ? fast_log_f32(P[s]) : -690.7755f; }
            }
        }
        int root_pat = 0;
        for (int u = 0; u < B; ++u) if (syn_bytes[plan.blk_rows[static_cast<std::size_t>(b)][static_cast<std::size_t>(u)]]) root_pat |= (1 << u);
        if (!((reach >> root_pat) & 1ULL)) sd.root_reachable = false;
        sd.root_plo += static_cast<double>(sd.logp_tables[static_cast<std::size_t>(lbase + root_pat)]);
    }

    const std::size_t nt = plan.col_touches.size();
    sd.touch_unopen_syn.resize(nt); sd.touch_open_syn.resize(nt * 4U);
    for (std::size_t i = 0; i < nt; ++i) {
        const KikuchiColTouch& ct = plan.col_touches[i];
        std::uint8_t um = 0U;
        for (int u = 0; u < static_cast<int>(ct.n_unopen); ++u) {
            if (syn_bytes[ct.unopen_row[static_cast<std::size_t>(u)]]) um |= static_cast<std::uint8_t>(1U << ct.unopen_pos[static_cast<std::size_t>(u)]);
        }
        sd.touch_unopen_syn[i] = um;
        for (int u = 0; u < static_cast<int>(ct.n_open); ++u) {
            sd.touch_open_syn[i * 4U + static_cast<std::size_t>(u)] = syn_bytes[ct.open_row[static_cast<std::size_t>(u)]] ? 1U : 0U;
        }
    }
}

// Added 2026-12-19, AGPL-3.0-only. Passive path membership and mass audit.
// No trace value is used in search or pruning.
struct TrackAudit {
    const unsigned char *sample=nullptr;
    size_t n=0;
    const double *prior=nullptr;
    // 2026-12-19 extended passive audit to twelve logical bits.
    // QEC Audit: no mark storage on decoder-only calls. For an audit, store
    // exactly the requested frame space and reject any out-of-range final label.
    std::vector<long double> masses[2];
    int survivor[2]{-1,-1};
    int direction=0;
};
static thread_local TrackAudit *audit_ctx=nullptr;
struct AuditGuard {
    TrackAudit *saved;
    AuditGuard(TrackAudit *v):saved(audit_ctx){audit_ctx=v;}
    ~AuditGuard(){audit_ctx=saved;}
};
template <std::size_t LogicalLimbs, std::size_t DetLimbs, bool TrackWitness = false>
DecodeResult decode_guided_v2_impl(
    const NativeModel& model, const KikuchiPlan& plan, const DualShotDataF32& sd,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome, int K, double Delta,
    bool reach_prune, bool use_fp0, bool use_fp1,
    pm3::PM3SoAWorkspaceT<LogicalLimbs, DetLimbs>& ws, pm3::PM3AdaptiveBuffers& ab,
    DPWorkspaceV2& w7ws, DPTelemetry& tel, std::uint32_t& quiet_skip_cols,
    pm3::PM3WitnessOut* witness_out = nullptr
) {
    using Key4 = Key4T<LogicalLimbs, DetLimbs>;
    const double t_start = now_sec();
    DecodeResult result;
    quiet_skip_cols = 0U;
    if constexpr (TrackWitness) {
        if (witness_out != nullptr) witness_out->coset_witnesses.clear();
    }
    const int n_log = model.n_logical_limbs;
    const std::size_t n_cols = model.columns.size();

    if (reach_prune && !sd.root_reachable) {
        result.ok = false; result.stats.no_path_count = 1; tel.wall_s = now_sec() - t_start; return result;
    }

    auto& cur_keys = ws.cur_keys; auto& cur_hashes = ws.cur_hashes;
    auto& cur_plm = ws.cur_plm; auto& cur_plo = ws.cur_plo;
    auto& next_keys = ws.next_keys; auto& next_hashes = ws.next_hashes;
    auto& next_plm = ws.next_plm; auto& next_plo = ws.next_plo;

    cur_keys.assign(1U, Key4{});
    cur_hashes.assign(1U, pm3::kHasLinearHardwareCRC ? 0ULL : pm3::pm3_hash_key4_words(cur_keys[0], 0, n_log));
    cur_plm.assign(1U, 0.0);
    cur_plo.assign(1U, sd.root_plo);
    if constexpr (TrackWitness) {
        ws.cur_br_lp.assign(1U, 0.0);
        ws.cur_dag.assign(1U, 0U);
        ws.dag_arena.clear();
        ws.dag_arena.push_back(pm3::PM3DagNode{0U, -1});
    }

    WitnessPaths paths(ws.dag_arena);

    double phys_shift = 0.0, plo_shift = 0.0;

    auto& gm_keys = ws.gm_keys; auto& gm_hashes = ws.gm_hashes;
    auto& gm_plm = ws.gm_plm; auto& gm_plo = ws.gm_plo; auto& gm_scores = ws.gm_scores;

    const float* logp_base = sd.logp_tables.data();
    const std::uint64_t* reach_base = sd.reach_tabs.data();

    std::array<std::uint64_t, DetLimbs> or_det{};
    bool or_det_valid = false;
    double cached_best_r = 0.0, cached_min_r = 0.0;

    auto flush_plo_shift = [&]() {
        if (plo_shift != 0.0) {
            const std::size_t np = cur_plo.size(); double* p = cur_plo.data();
            for (std::size_t i = 0; i < np; ++i) p[i] += plo_shift;
            plo_shift = 0.0;
        }
    };

    auto compute_or_det = [&](int nb) {
        if (or_det_valid) return;
        or_det.fill(0ULL);
        const std::size_t np = cur_keys.size(); const Key4* ck_p = cur_keys.data();
        double br = -std::numeric_limits<double>::infinity(), mr = std::numeric_limits<double>::infinity();
        for (std::size_t ui = 0; ui < np; ++ui) {
            const auto& d = ck_p[ui].det;
            for (int s = 0; s < nb; ++s) or_det[static_cast<std::size_t>(s)] |= d[static_cast<std::size_t>(s)];
            const double sc = cur_plm[ui] + (cur_plo[ui] + plo_shift);
            if (sc > br) br = sc;
            if (sc < mr) mr = sc;
        }
        cached_best_r = br; cached_min_r = mr; or_det_valid = true;
    };

    // At most four detector bits per block. Cache the two score changes
    // indexed by the open bits, with the syndrome already folded in.
    struct TouchPre {
        struct DeltaPair { float no, tog; };
        DeltaPair changes[16];
        std::uint8_t reach[16];
        std::uint8_t n_open;
        std::uint8_t open_slot[4], open_shift[4], open_pos[4];

        unsigned pattern(const Key4& key) const noexcept {
            unsigned value = 0;
            for (unsigned u = 0; u < n_open; ++u) {
                const auto bit = (key.det[open_slot[u]] >> open_shift[u]) & 1U;
                value |= static_cast<unsigned>(bit) << open_pos[u];
            }
            return value;
        }
    };
    TouchPre tpre[8];
    TrackAudit *audit=audit_ctx;
    size_t audit_state=0;
    const size_t none=std::numeric_limits<size_t>::max();
    std::vector<long double> cur_mass, next_mass, merged_mass;
    if(audit){
        if(n_log!=1||n_cols!=audit->n)throw std::invalid_argument("audit needs one logical word, one column per prior and standard path");
        cur_mass.push_back(1.);
    }

    for (std::size_t t = 0; t < n_cols; ++t) {
        if constexpr (TrackWitness) paths.compact_if_needed(ws.cur_dag);
        const Column& column = model.columns[t];
        const int col_orig = column.original_column_index;
        const std::size_t n_par = cur_keys.size();
        const double p_no_const = sd.col_no_error_log_const[t];
        const double p_tog_lo = sd.col_toggle_logodds[t];
        const bool toggle_finite = std::isfinite(p_tog_lo);
        const bool close_empty = (column.close_nonzero_count == 0);
        const bool id_keys = close_empty && column.active4_no_child_identity;
        const bool hash_id = id_keys && pm3::kHasLinearHardwareCRC &&
                             (column.active_nonzero_count == column.before_active_count4);

        const int ct_beg = plan.col_touch_off[t];
        const int ct_end = plan.col_touch_off[t + 1U];
        const int n_touch = ct_end - ct_beg;

        // FastPath0: Exact O(1) Quiet-Column Skip
        if (use_fp0 && id_keys && toggle_finite && (t + 1U < n_cols) && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
            compute_or_det(column.before_active_count4);
            if (cached_min_r >= cached_best_r - Delta + 1e-12) {
                bool quiet = true, no_ok_q = true, tog_ok_q = true;
                double d_no_c = 0.0, d_tog_c = 0.0;
                for (int ti = ct_beg; ti < ct_end; ++ti) {
                    if (sd.touch_unopen_syn[static_cast<std::size_t>(ti)] != 0U) { quiet = false; break; }
                    const KikuchiColTouch& ct = plan.col_touches[static_cast<std::size_t>(ti)];
                    const std::uint8_t* osyn = sd.touch_open_syn.data() + static_cast<std::size_t>(ti) * 4U;
                    for (int u = 0; u < static_cast<int>(ct.n_open); ++u) {
                        if (osyn[u] != 0U ||
                            ((or_det[static_cast<std::size_t>(ct.open_slot[static_cast<std::size_t>(u)])] >>
                              ct.open_shift[static_cast<std::size_t>(u)]) & 1ULL) != 0ULL) {
                            quiet = false; break;
                        }
                    }
                    if (!quiet) break;
                    const std::uint64_t ra = reach_base[static_cast<std::size_t>(ct.table_off + 1)];
                    if (reach_prune) {
                        if (!((ra >> 0) & 1ULL)) { no_ok_q = false; break; }
                        if (!((ra >> ct.tog_mask) & 1ULL)) tog_ok_q = false;
                    }
                    const std::size_t sb = static_cast<std::size_t>(1U << ct.n_bits);
                    const float* lb = logp_base + ct.logp_off; const float* la = lb + sb; const float v_bef = lb[0];
                    d_no_c += static_cast<double>(la[0] - v_bef);
                    if (tog_ok_q) d_tog_c += static_cast<double>(la[ct.tog_mask] - v_bef);
                }
                if (quiet && no_ok_q) {
                    bool skip_ok = !tog_ok_q;
                    if (!skip_ok) {
                        bool disjoint_k1 = column.toggle_has_new_active_bit;
                        if (!disjoint_k1) {
                            for (int s = 0; s < column.active_nonzero_count; ++s) {
                                const std::uint64_t tg = column.active_toggle_slots4[static_cast<std::size_t>(s)];
                                if (tg != 0ULL && (((~or_det[static_cast<std::size_t>(s)]) & tg) != 0ULL)) { disjoint_k1 = true; break; }
                            }
                        }
                        bool any_log_tog = false;
                        if (!disjoint_k1 && n_par == 1U) {
                            for (int l = 0; l < n_log; ++l) if (column.toggle_logical[static_cast<std::size_t>(l)] != 0ULL) { any_log_tog = true; break; }
                        }
                        if (disjoint_k1 || (any_log_tog && n_par == 1U)) {
                            if (p_tog_lo + (d_tog_c - d_no_c) < -(Delta + 1e-7)) skip_ok = true;
                        }
                    }
                    if (skip_ok) {
                        // No surviving toggle. Same state indices and no-branch odds.
                        if (audit && audit->sample[col_orig]) audit_state=none;
                        ++tel.processed_cols; ++quiet_skip_cols;
                        phys_shift += p_no_const; plo_shift += d_no_c;
                        cached_best_r += d_no_c; cached_min_r += d_no_c;
                        tel.total_post_states += n_par;
                        if (n_par > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(n_par);
                        continue;
                    }
                }
            }
        }

        flush_plo_shift();
        ++tel.processed_cols;
        tel.transition_evals += toggle_finite ? (2ULL * n_par) : n_par;
        phys_shift += p_no_const;

        bool full_reach = true;
        if (n_touch <= 8) {
            for (int ti = 0; ti < n_touch; ++ti) {
                const int gti = ct_beg + ti;
                const auto& ct = plan.col_touches[static_cast<std::size_t>(gti)];
                auto& tp = tpre[ti];
                tp.n_open = ct.n_open;
                unsigned base = sd.touch_unopen_syn[gti];
                for (unsigned u = 0; u < ct.n_open; ++u) {
                    tp.open_slot[u] = static_cast<std::uint8_t>(ct.open_slot[u]);
                    tp.open_shift[u] = ct.open_shift[u];
                    tp.open_pos[u] = ct.open_pos[u];
                    base |= unsigned(sd.touch_open_syn[4 * gti + u]) << ct.open_pos[u];
                }
                const auto ra = reach_base[ct.table_off + 1];
                const unsigned states = 1U << ct.n_bits;
                const float* before = logp_base + ct.logp_off;
                const float* after = before + states;
                full_reach &= !reach_prune || (ra & ((1ULL << states) - 1)) == (1ULL << states) - 1;
                for (unsigned bits = 0; bits < states; ++bits) {
                    const unsigned no = bits ^ base, tog = no ^ ct.tog_mask;
                    tp.changes[bits] = {after[no] - before[no], after[tog] - before[no]};
                    tp.reach[bits] = static_cast<std::uint8_t>(((ra >> no) & 1U) | (((ra >> tog) & 1U) << 1));
                }
            }
        }

        auto eval_touch = [&](const Key4& pkey, double base_plo, bool& no_ok, bool& tog_ok,
                              double& no_plo, double& tog_plo) noexcept {
            no_plo = base_plo;
            tog_plo = base_plo;
            if (full_reach) {
                for (int ti = 0; ti < n_touch; ++ti) {
                    const auto& tp = tpre[ti];
                    const auto d = tp.changes[tp.pattern(pkey)];
                    no_plo += d.no;
                    tog_plo += d.tog;
                }
                return;
            }
            for (int ti = 0; ti < n_touch; ++ti) {
                const auto& tp = tpre[ti];
                const unsigned bits = tp.pattern(pkey);
                no_ok &= (tp.reach[bits] & 1U) != 0;
                tog_ok &= (tp.reach[bits] & 2U) != 0;
                if (!no_ok && !tog_ok) return;
                if (no_ok) no_plo += tp.changes[bits].no;
                if (tog_ok) tog_plo += tp.changes[bits].tog;
            }
        };

        // FastPath1: Lazy-K1 Split
        if (use_fp1 && close_empty && toggle_finite && column.no_child_injective4 && n_touch <= 8) {
            bool disjoint_k1 = column.toggle_has_new_active_bit;
            if (!disjoint_k1 && id_keys) {
                compute_or_det(column.before_active_count4);
                for (int s = 0; s < column.active_nonzero_count; ++s) {
                    if (((~or_det[static_cast<std::size_t>(s)]) & column.active_toggle_slots4[static_cast<std::size_t>(s)]) != 0ULL) {
                        disjoint_k1 = true; break;
                    }
                }
            }
            or_det_valid = false;

            if (disjoint_k1 || (id_keys && hash_id)) {
                w7ws.tmp_plo0.resize(n_par); w7ws.tmp_plo1.resize(n_par);
                w7ws.tmp_sc0.resize(n_par); w7ws.tmp_sc1.resize(n_par);
                w7ws.tmp_ok0.resize(n_par); w7ws.tmp_ok1.resize(n_par);
                double* plo0_p = w7ws.tmp_plo0.data(); double* plo1_p = w7ws.tmp_plo1.data();
                double* sc0_p = w7ws.tmp_sc0.data(); double* sc1_p = w7ws.tmp_sc1.data();
                std::uint8_t* ok0_p = w7ws.tmp_ok0.data(); std::uint8_t* ok1_p = w7ws.tmp_ok1.data();
                const Key4* ck_p = cur_keys.data(); const double* cplm_p = cur_plm.data(); const double* cplo_p = cur_plo.data();

                double best_sc0 = -std::numeric_limits<double>::infinity();
                double min_sc0 = std::numeric_limits<double>::infinity();
                double max_sc1 = -std::numeric_limits<double>::infinity();
                bool all_no_ok = true, any_ok = false;

                for (std::size_t ui = 0; ui < n_par; ++ui) {
                    bool nok = true, tok = true; double p0, p1;
                    eval_touch(ck_p[ui], cplo_p[ui], nok, tok, p0, p1);
                    ok0_p[ui] = nok ? 1U : 0U; ok1_p[ui] = tok ? 1U : 0U;
                    if (nok) {
                        plo0_p[ui] = p0; const double s0 = cplm_p[ui] + p0; sc0_p[ui] = s0;
                        if (s0 > best_sc0) best_sc0 = s0;
                        if (s0 < min_sc0) min_sc0 = s0;
                        any_ok = true;
                    } else { all_no_ok = false; sc0_p[ui] = -std::numeric_limits<double>::infinity(); }
                    if (tok) {
                        plo1_p[ui] = p1; const double s1 = (cplm_p[ui] + p_tog_lo) + p1; sc1_p[ui] = s1;
                        if (s1 > max_sc1) max_sc1 = s1;
                        any_ok = true;
                    } else { sc1_p[ui] = -std::numeric_limits<double>::infinity(); }
                }
                if (!any_ok) { result.ok = false; result.stats.no_path_count = 1; tel.wall_s = now_sec() - t_start; return result; }

                const double best_sc_pre = std::max(best_sc0, max_sc1);
                double cutoff = best_sc_pre - Delta;
                double best_sc_final = best_sc_pre;
                bool any_merged = false;
                // 2026-12-20. Frozen filter, auxiliary odds for actual retained paths.
                const bool marked_toggle=audit && audit->sample[col_orig];
                size_t am_no=marked_toggle?none:audit_state;
                long double am_odds=0;
                if(audit){long double p=audit->prior[col_orig]; am_odds=p/(1.L-p);}
                const double* plm0_src = cplm_p;
                const double* br0_src = nullptr;
                const std::uint32_t* dag0_src = nullptr;
                if constexpr (TrackWitness) {
                    br0_src = ws.cur_br_lp.data();
                    dag0_src = ws.cur_dag.data();
                }

                if (disjoint_k1) {
                    if (id_keys && all_no_ok && max_sc1 < cutoff && min_sc0 >= cutoff && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                        if(audit){if(any_merged)cur_mass.swap(merged_mass);audit_state=am_no;}
                        cur_plo.swap(w7ws.tmp_plo0);
                        if (!hash_id) for (std::size_t ui = 0; ui < n_par; ++ui) cur_hashes[ui] = pm3::pm3_active4_hash_after(cur_keys[ui], column, n_log);
                        if (n_par > tel.max_after_delta) tel.max_after_delta = static_cast<std::uint32_t>(n_par);
                        tel.total_post_states += n_par;
                        if (n_par > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(n_par);
                        continue;
                    }
                    w7ws.surv0.clear(); w7ws.surv1.clear();
                    for (std::size_t ui = 0; ui < n_par; ++ui) {
                        if (ok0_p[ui] && sc0_p[ui] >= cutoff) w7ws.surv0.push_back(static_cast<std::uint32_t>(ui));
                        if (ok1_p[ui] && sc1_p[ui] >= cutoff) w7ws.surv1.push_back(static_cast<std::uint32_t>(ui));
                    }
                } else {
                    const double c0_lb = best_sc_pre - Delta - 1e-4;
                    const double skip_thr = (Delta < 1e8) ? (c0_lb - 30.0) : -std::numeric_limits<double>::infinity();
                    w7ws.surv1.clear();
                    if (max_sc1 < skip_thr) {
                        cutoff = best_sc0 - Delta; best_sc_final = best_sc0;
                        if (all_no_ok && min_sc0 >= cutoff && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                            if(audit){if(any_merged)cur_mass.swap(merged_mass);audit_state=am_no;}
                        cur_plo.swap(w7ws.tmp_plo0);
                            if (n_par > tel.max_after_delta) tel.max_after_delta = static_cast<std::uint32_t>(n_par);
                            tel.total_post_states += n_par;
                            if (n_par > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(n_par);
                            continue;
                        }
                    } else {
                        const std::size_t b_cnt = pm3::pm3_next_pow2_cap(n_par * 2U + 2U), b_mask = b_cnt - 1U;
                        if (ab.dir.size() < b_cnt) { ab.dir.assign(b_cnt, 0ULL); ab.dir_gen = 1U; }
                        else if (++ab.dir_gen == 0U) { std::fill(ab.dir.begin(), ab.dir.end(), 0ULL); ab.dir_gen = 1U; }
                        const std::uint64_t gm_gen_hi = static_cast<std::uint64_t>(ab.dir_gen) << 48;
                        std::uint64_t* gm_dir_p = ab.dir.data();
                        for (std::size_t u = 0; u < n_par; ++u) {
                            if (!ok0_p[u]) continue;
                            const std::uint64_t hi = cur_hashes[u];
                            std::size_t slot = static_cast<std::size_t>(hi) & b_mask;
                            while ((gm_dir_p[slot] & 0xFFFF000000000000ULL) == gm_gen_hi) slot = (slot + 1U) & b_mask;
                            gm_dir_p[slot] = gm_gen_hi | ((hi >> 16) & 0x0000FFFFF0000000ULL) | static_cast<std::uint64_t>(u + 1U);
                        }
                        const std::uint64_t col_dh_c = pm3::pm3_active4_col_delta_hash<LogicalLimbs>(column, n_log);
                        double* plm0_mut = nullptr; double best_sc1_st = -std::numeric_limits<double>::infinity();
                        double* br0_mut = nullptr; std::uint32_t* dag0_mut = nullptr;
                        for (std::size_t v = 0; v < n_par; ++v) {
                            if (!ok1_p[v] || sc1_p[v] < skip_thr) continue;
                            const std::uint64_t hk = cur_hashes[v] ^ col_dh_c;
                            const std::uint64_t expected_hi = gm_gen_hi | ((hk >> 16) & 0x0000FFFFF0000000ULL);
                            std::size_t slot = static_cast<std::size_t>(hk) & b_mask;
                            bool merged_v = false;
                            while (true) {
                                const std::uint64_t entry = gm_dir_p[slot];
                                if ((entry & 0xFFFF000000000000ULL) != gm_gen_hi) break;
                                if ((entry ^ expected_hi) < (1ULL << 28)) {
                                    const std::size_t u = static_cast<std::size_t>(entry & 0x0FFFFFFFULL) - 1U;
                                    Key4 tk = ck_p[v];
                                    logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                                    apply_active_toggle_to_child_active4(tk, column);
                                    if (active4_key_equal_after(ck_p[u], tk, column, n_log)) {
                                        if (!any_merged) {
                                            if(audit) merged_mass=cur_mass;
                                            w7ws.tmp_plm0 = cur_plm; plm0_mut = w7ws.tmp_plm0.data(); plm0_src = plm0_mut;
                                            if constexpr (TrackWitness) {
                                                w7ws.tmp_br0 = ws.cur_br_lp; w7ws.tmp_dag0 = ws.cur_dag;
                                                br0_mut = w7ws.tmp_br0.data(); dag0_mut = w7ws.tmp_dag0.data();
                                                br0_src = br0_mut; dag0_src = dag0_mut;
                                            }
                                            any_merged = true;
                                        }
                                        if(audit){
                                            merged_mass[u]+=am_odds*cur_mass[v];
                                            if(marked_toggle && audit_state==v)am_no=u;
                                        }
                                        plm0_mut[u] = pm3::pm3_logaddexp(plm0_mut[u], cplm_p[v] + p_tog_lo);
                                        if constexpr (TrackWitness) {
                                            const double cand_br = ws.cur_br_lp[v] + p_tog_lo;
                                            if (cand_br > br0_mut[u]) {
                                                br0_mut[u] = cand_br;
                                                dag0_mut[u] = paths.append(ws.cur_dag[v], col_orig);
                                            }
                                        }
                                        const double ns0 = plm0_mut[u] + plo0_p[u];
                                        sc0_p[u] = ns0; if (ns0 > best_sc0) best_sc0 = ns0;
                                        merged_v = true; break;
                                    }
                                }
                                slot = (slot + 1U) & b_mask;
                            }
                            if (!merged_v && sc1_p[v] >= c0_lb) { w7ws.surv1.push_back(static_cast<std::uint32_t>(v)); if (sc1_p[v] > best_sc1_st) best_sc1_st = sc1_p[v]; }
                        }
                        best_sc_final = std::max(best_sc0, best_sc1_st); cutoff = best_sc_final - Delta;
                        if (!w7ws.surv1.empty()) {
                            std::size_t w = 0U;
                            for (std::size_t r = 0U; r < w7ws.surv1.size(); ++r) { const std::uint32_t v = w7ws.surv1[r]; if (sc1_p[v] >= cutoff) w7ws.surv1[w++] = v; }
                            w7ws.surv1.resize(w);
                        }
                        if (w7ws.surv1.empty() && all_no_ok && (K <= 0 || n_par <= static_cast<std::size_t>(K))) {
                            bool all_ge = (min_sc0 >= cutoff);
                            if (!all_ge && any_merged) { all_ge = true; for (std::size_t u = 0; u < n_par; ++u) if (sc0_p[u] < cutoff) { all_ge = false; break; } }
                            if (all_ge) {
                                if(audit){if(any_merged)cur_mass.swap(merged_mass);audit_state=am_no;}
                        cur_plo.swap(w7ws.tmp_plo0);
                                if (any_merged) {
                                    cur_plm.swap(w7ws.tmp_plm0);
                                    if constexpr (TrackWitness) {
                                        ws.cur_br_lp.swap(w7ws.tmp_br0);
                                        ws.cur_dag.swap(w7ws.tmp_dag0);
                                    }
                                }
                                if (n_par > tel.max_after_delta) tel.max_after_delta = static_cast<std::uint32_t>(n_par);
                                tel.total_post_states += n_par; if (n_par > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(n_par);
                                continue;
                            }
                        }
                    }
                    w7ws.surv0.clear();
                    for (std::size_t u = 0; u < n_par; ++u) if (ok0_p[u] && sc0_p[u] >= cutoff) w7ws.surv0.push_back(static_cast<std::uint32_t>(u));
                }

                const std::size_t n0 = w7ws.surv0.size(), n1 = w7ws.surv1.size(), n_ad = n0 + n1;
                if (n_ad > tel.max_after_delta) tel.max_after_delta = static_cast<std::uint32_t>(n_ad);
                const std::uint64_t col_dh = hash_id ? pm3::pm3_active4_col_delta_hash<LogicalLimbs>(column, n_log) : 0ULL;

                if (K <= 0 || n_ad <= static_cast<std::size_t>(K)) {
                    next_keys.resize(n_ad); next_hashes.resize(n_ad); next_plm.resize(n_ad); next_plo.resize(n_ad);
                    if constexpr (TrackWitness) { ws.next_br_lp.resize(n_ad); ws.next_dag.resize(n_ad); }
                    for (std::size_t i = 0; i < n0; ++i) {
                        const std::uint32_t ui = w7ws.surv0[i];
                        if (id_keys) next_keys[i] = ck_p[ui]; else pm3::pm3_fill_no_child_key(next_keys[i], ck_p[ui], column, ck_p[ui].logical);
                        next_hashes[i] = hash_id ? cur_hashes[ui] : pm3::pm3_active4_hash_after(next_keys[i], column, n_log);
                        next_plm[i] = plm0_src[ui]; next_plo[i] = plo0_p[ui];
                        if constexpr (TrackWitness) { ws.next_br_lp[i] = br0_src[ui]; ws.next_dag[i] = dag0_src[ui]; }
                    }
                    for (std::size_t i = 0; i < n1; ++i) {
                        const std::uint32_t ui = w7ws.surv1[i]; const std::size_t dst = n0 + i;
                        if (id_keys) next_keys[dst] = ck_p[ui]; else pm3::pm3_fill_no_child_key(next_keys[dst], ck_p[ui], column, ck_p[ui].logical);
                        logical_xor_inplace(next_keys[dst].logical, column.toggle_logical, n_log);
                        apply_active_toggle_to_child_active4(next_keys[dst], column);
                        next_hashes[dst] = hash_id ? (cur_hashes[ui] ^ col_dh) : pm3::pm3_active4_hash_after(next_keys[dst], column, n_log);
                        next_plm[dst] = cplm_p[ui] + p_tog_lo; next_plo[dst] = plo1_p[ui];
                        if constexpr (TrackWitness) {
                            ws.next_br_lp[dst] = ws.cur_br_lp[ui] + p_tog_lo;
                            ws.next_dag[dst] = paths.append(ws.cur_dag[ui], col_orig);
                        }
                    }
                } else {
                    ++tel.cap_cols;
                    w7ws.comb_scores.resize(n_ad); w7ws.comb_ids.resize(n_ad);
                    for (std::size_t i = 0; i < n0; ++i) { const std::uint32_t ui = w7ws.surv0[i]; w7ws.comb_scores[i] = sc0_p[ui]; w7ws.comb_ids[i] = ui; }
                    for (std::size_t i = 0; i < n1; ++i) { const std::uint32_t ui = w7ws.surv1[i]; w7ws.comb_scores[n0 + i] = sc1_p[ui]; w7ws.comb_ids[n0 + i] = ui | 0x80000000U; }
                    auto better_c = [&](std::uint32_t a, std::uint32_t b) noexcept {
                        if (w7ws.comb_scores[a] != w7ws.comb_scores[b]) return w7ws.comb_scores[a] > w7ws.comb_scores[b];
                        return w7ws.comb_ids[a] < w7ws.comb_ids[b];
                    };
                    pm3::pm3_prune_scores_histogram_prefiltered(w7ws.comb_scores.data(), n_ad, K, best_sc_final, w7ws.comb_surv, w7ws.comb_crit, w7ws.comb_bins, better_c);
                    const std::size_t n_surv = w7ws.comb_surv.size();
                    next_keys.resize(n_surv); next_hashes.resize(n_surv); next_plm.resize(n_surv); next_plo.resize(n_surv);
                    if constexpr (TrackWitness) { ws.next_br_lp.resize(n_surv); ws.next_dag.resize(n_surv); }
                    for (std::size_t i = 0; i < n_surv; ++i) {
                        const std::uint32_t id = w7ws.comb_ids[w7ws.comb_surv[i]];
                        const bool is_tog = (id & 0x80000000U) != 0U; const std::uint32_t ui = id & 0x7FFFFFFFU;
                        if (id_keys) next_keys[i] = ck_p[ui]; else pm3::pm3_fill_no_child_key(next_keys[i], ck_p[ui], column, ck_p[ui].logical);
                        if (is_tog) {
                            logical_xor_inplace(next_keys[i].logical, column.toggle_logical, n_log);
                            apply_active_toggle_to_child_active4(next_keys[i], column);
                            next_hashes[i] = hash_id ? (cur_hashes[ui] ^ col_dh) : pm3::pm3_active4_hash_after(next_keys[i], column, n_log);
                            next_plm[i] = cplm_p[ui] + p_tog_lo; next_plo[i] = plo1_p[ui];
                            if constexpr (TrackWitness) {
                                ws.next_br_lp[i] = ws.cur_br_lp[ui] + p_tog_lo;
                                ws.next_dag[i] = paths.append(ws.cur_dag[ui], col_orig);
                            }
                        } else {
                            next_hashes[i] = hash_id ? cur_hashes[ui] : pm3::pm3_active4_hash_after(next_keys[i], column, n_log);
                            next_plm[i] = plm0_src[ui]; next_plo[i] = plo0_p[ui];
                            if constexpr (TrackWitness) { ws.next_br_lp[i] = br0_src[ui]; ws.next_dag[i] = dag0_src[ui]; }
                        }
                    }
                }
                if(audit){
                    const auto& nm=any_merged?merged_mass:cur_mass;
                    size_t which=none;
                    next_mass.resize(next_keys.size());
                    auto child=[&](size_t i,size_t ui,bool toggle){
                        next_mass[i]=toggle ? cur_mass[ui]*am_odds : nm[ui];
                        if(toggle ? (marked_toggle&&audit_state==ui) : (am_no==ui))which=i;
                    };
                    if(K<=0||n_ad<=size_t(K)){
                        for(size_t i=0;i<n0;i++)child(i,w7ws.surv0[i],false);
                        for(size_t i=0;i<n1;i++)child(i+n0,w7ws.surv1[i],true);
                    }else{
                        for(size_t i=0;i<next_keys.size();i++){
                            auto id=w7ws.comb_ids[w7ws.comb_surv[i]];
                            child(i,id&0x7FFFFFFFU,id>>31);
                        }
                    }
                    cur_mass.swap(next_mass);audit_state=which;
                }
                cur_keys.swap(next_keys); cur_hashes.swap(next_hashes); cur_plm.swap(next_plm); cur_plo.swap(next_plo);
                if constexpr (TrackWitness) { ws.cur_br_lp.swap(ws.next_br_lp); ws.cur_dag.swap(ws.next_dag); }
                tel.total_post_states += cur_keys.size();
                if (cur_keys.size() > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(cur_keys.size());
                continue;
            }
        }

        // With unchanged detector slots, each parent emits itself and itself
        // XOR the column. Only two parents can produce the same pair. Keep the
        // general sweep's first-seen order, including exact score ties.
        if constexpr (TrackWitness) {
            if (!audit && !use_fp1 && hash_id && toggle_finite && n_touch <= 8 &&
                n_par >= 32 && n_par <= 0x7fffffffU) {
                const auto delta_hash = pm3::pm3_active4_col_delta_hash<LogicalLimbs>(column, n_log);
                auto& pairs = w7ws.pair_slots;
                const std::size_t slots = pm3::pm3_next_pow2_cap(n_par);
                pairs.assign(slots, 0);
                gm_plm.resize(2 * n_par);
                gm_plo.resize(2 * n_par);
                auto& winner = ws.gm_dag;
                winner.resize(2 * n_par);

                // Low bit selects the branch. Materialize a key only to verify
                // a hash match, break a score tie or retain a survivor.
                auto child = [&](std::uint32_t id) {
                    Key4 key = cur_keys[id >> 1];
                    if (id & 1U) {
                        logical_xor_inplace(key.logical, column.toggle_logical, n_log);
                        apply_active_toggle_to_child_active4(key, column);
                    }
                    return key;
                };
                auto branch = [&](std::uint32_t id) {
                    const double value = ws.cur_br_lp[id >> 1];
                    return (id & 1U) ? value + p_tog_lo : value;
                };
                std::size_t count = 0;
                bool complete = delta_hash != 0;
                for (std::uint32_t u = 0; complete && u < n_par; ++u) {
                    double p0, p1;
                    bool no = true, tog = true;
                    eval_touch(cur_keys[u], cur_plo[u], no, tog, p0, p1);
                    if (!no || !tog) {
                        // Incomplete pairs require the general merge below.
                        complete = false;
                        break;
                    }

                    const auto h = cur_hashes[u];
                    const auto other = h ^ delta_hash;
                    std::size_t slot = std::min(h, other) & (slots - 1);
                    for (;;) {
                        const std::uint64_t entry = pairs[slot];
                        if (!entry) {
                            pairs[slot] = (std::uint64_t{u} << 32) | (count + 1);
                            gm_plm[count] = cur_plm[u];
                            gm_plm[count + 1] = cur_plm[u] + p_tog_lo;
                            gm_plo[count] = p0;
                            gm_plo[count + 1] = p1;
                            winner[count] = 2 * u;
                            winner[count + 1] = 2 * u + 1;
                            count += 2;
                            break;
                        }
                        const auto v = static_cast<std::uint32_t>(entry >> 32);
                        if (cur_hashes[v] == other &&
                            active4_key_equal_after(cur_keys[v], child(2 * u + 1), column, n_log)) {
                            const auto a = static_cast<std::uint32_t>(entry) - 1;
                            gm_plm[a] = pm3::pm3_logaddexp(gm_plm[a], cur_plm[u] + p_tog_lo);
                            gm_plm[a + 1] = pm3::pm3_logaddexp(gm_plm[a + 1], cur_plm[u]);
                            if (branch(2 * u + 1) > branch(winner[a])) winner[a] = 2 * u + 1;
                            if (branch(2 * u) > branch(winner[a + 1])) winner[a + 1] = 2 * u;
                            break;
                        }
                        slot = (slot + 1) & (slots - 1);
                    }
                }
                if (complete) {
                    gm_scores.resize(count);
                    double best = -std::numeric_limits<double>::infinity();
                    for (std::size_t i = 0; i < count; ++i) {
                        gm_scores[i] = gm_plm[i] + gm_plo[i];
                        best = std::max(best, gm_scores[i]);
                    }
                    auto better = [&](std::uint32_t a, std::uint32_t b) {
                        if (gm_scores[a] != gm_scores[b]) return gm_scores[a] > gm_scores[b];
                        if (gm_plm[a] != gm_plm[b]) return gm_plm[a] > gm_plm[b];
                        return active4_key_less_after(child(winner[a]), child(winner[b]), column, n_log);
                    };
                    std::size_t admitted = 0;
                    pm3::pm3_prune_scores_histogram_exact(gm_scores.data(), count, K, best, Delta,
                        ab.surv, ab.crit_buf, ab.bin_buf, better, &admitted);
                    tel.max_after_delta = std::max(tel.max_after_delta, static_cast<std::uint32_t>(admitted));
                    if (K > 0 && admitted > static_cast<std::size_t>(K)) ++tel.cap_cols;

                    const std::size_t n = ab.surv.size();
                    next_keys.resize(n); next_hashes.resize(n);
                    next_plm.resize(n); next_plo.resize(n);
                    ws.next_br_lp.resize(n); ws.next_dag.resize(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto a = ab.surv[i];
                        const auto id = winner[a];
                        next_keys[i] = child(id);
                        next_hashes[i] = cur_hashes[id >> 1] ^ ((id & 1U) ? delta_hash : 0);
                        next_plm[i] = gm_plm[a];
                        next_plo[i] = gm_plo[a];
                        ws.next_br_lp[i] = branch(id);
                        const auto parent = ws.cur_dag[id >> 1];
                        ws.next_dag[i] = (id & 1U) ? paths.append(parent, col_orig) : parent;
                    }
                    or_det_valid = false;
                    cur_keys.swap(next_keys); cur_hashes.swap(next_hashes);
                    cur_plm.swap(next_plm); cur_plo.swap(next_plo);
                    ws.cur_br_lp.swap(ws.next_br_lp); ws.cur_dag.swap(ws.next_dag);
                    tel.total_post_states += n;
                    tel.max_post_states = std::max(tel.max_post_states, static_cast<std::uint32_t>(n));
                    continue;
                }
            }
        }

        // General path
        size_t audit_merged=none, audit_parent=none;
        long double audit_odds=0;
        if(audit){
            if(col_orig<0 || size_t(col_orig)>=audit->n)throw std::invalid_argument("bad audit mapping");
            merged_mass.clear();merged_mass.reserve(2U*n_par);
            double p=audit->prior[col_orig];
            audit_odds=p/(1.L-p);
        }
        auto take_audit=[&](size_t i,bool toggle){
            if(!audit)return;
            if(i==merged_mass.size())merged_mass.push_back(0.);
            merged_mass[i]+=cur_mass[audit_parent]*(toggle?audit_odds:1.);
            if(audit_state==audit_parent && int(toggle)==audit->sample[col_orig])audit_merged=i;
        };
        or_det_valid = false;
        gm_keys.clear(); gm_hashes.clear(); gm_plm.clear(); gm_plo.clear(); gm_scores.clear();
        const std::size_t gm_cap = n_par * 2U + 4U;
        gm_keys.reserve(gm_cap); gm_hashes.reserve(gm_cap); gm_plm.reserve(gm_cap); gm_plo.reserve(gm_cap);
        if constexpr (TrackWitness) {
            ws.gm_br_lp.clear(); ws.gm_dag.clear();
            ws.gm_br_lp.reserve(gm_cap); ws.gm_dag.reserve(gm_cap);
        }
        const std::size_t b_cnt = pm3::pm3_next_pow2_cap(n_par * 2U + 2U), b_mask = b_cnt - 1U;
        bool use_merge_index = false; std::uint64_t gm_gen_hi = 0ULL; std::uint64_t* gm_dir_p = nullptr;
        const std::uint64_t col_dh = hash_id ? pm3::pm3_active4_col_delta_hash<LogicalLimbs>(column, n_log) : 0ULL;

        auto emit_h = [&](const Key4& key, std::uint64_t hk, double plm, double plo,
                          double br_lp, std::uint32_t parent_dag, bool is_tog) {
            if (!use_merge_index) {
                const std::size_t gm_n = gm_keys.size();
                for (std::size_t idx = 0; idx < gm_n; ++idx) {
                    if (gm_hashes[idx] == hk && active4_key_equal_after(gm_keys[idx], key, column, n_log)) {
                        take_audit(idx,is_tog); gm_plm[idx] = pm3::pm3_logaddexp(gm_plm[idx], plm);
                        if constexpr (TrackWitness) {
                            if (br_lp > ws.gm_br_lp[idx]) {
                                ws.gm_br_lp[idx] = br_lp;
                                ws.gm_dag[idx] = paths.pending(parent_dag, is_tog);
                            }
                        }
                        return;
                    }
                }
                take_audit(gm_keys.size(),is_tog); gm_keys.push_back(key); gm_hashes.push_back(hk); gm_plm.push_back(plm); gm_plo.push_back(plo);
                if constexpr (TrackWitness) {
                    ws.gm_br_lp.push_back(br_lp);
                    ws.gm_dag.push_back(paths.pending(parent_dag, is_tog));
                }
                if (gm_keys.size() >= kLinearMergeLimit) {
                    if (ab.dir.size() < b_cnt) { ab.dir.assign(b_cnt, 0ULL); ab.dir_gen = 1U; }
                    else if (++ab.dir_gen == 0U) { std::fill(ab.dir.begin(), ab.dir.end(), 0ULL); ab.dir_gen = 1U; }
                    gm_gen_hi = static_cast<std::uint64_t>(ab.dir_gen) << 48; gm_dir_p = ab.dir.data();
                    for (std::size_t idx = 0; idx < gm_keys.size(); ++idx) {
                        const std::uint64_t hi = gm_hashes[idx];
                        std::size_t slot = static_cast<std::size_t>(hi) & b_mask;
                        while ((gm_dir_p[slot] & 0xFFFF000000000000ULL) == gm_gen_hi) slot = (slot + 1U) & b_mask;
                        gm_dir_p[slot] = gm_gen_hi | ((hi >> 16) & 0x0000FFFFF0000000ULL) | static_cast<std::uint64_t>(idx + 1U);
                    }
                    use_merge_index = true;
                }
                return;
            }
            const std::uint64_t expected_hi = gm_gen_hi | ((hk >> 16) & 0x0000FFFFF0000000ULL);
            std::size_t slot = static_cast<std::size_t>(hk) & b_mask;
            while (true) {
                const std::uint64_t entry = gm_dir_p[slot];
                if ((entry & 0xFFFF000000000000ULL) != gm_gen_hi) {
                    const std::size_t idx = gm_keys.size(); gm_dir_p[slot] = expected_hi | static_cast<std::uint64_t>(idx + 1U);
                    take_audit(gm_keys.size(),is_tog); gm_keys.push_back(key); gm_hashes.push_back(hk); gm_plm.push_back(plm); gm_plo.push_back(plo);
                    if constexpr (TrackWitness) {
                        ws.gm_br_lp.push_back(br_lp);
                        ws.gm_dag.push_back(paths.pending(parent_dag, is_tog));
                    }
                    return;
                }
                if ((entry ^ expected_hi) < (1ULL << 28)) {
                    const std::size_t idx = static_cast<std::size_t>(entry & 0x0FFFFFFFULL) - 1U;
                    if (active4_key_equal_after(gm_keys[idx], key, column, n_log)) {
                        take_audit(idx,is_tog); gm_plm[idx] = pm3::pm3_logaddexp(gm_plm[idx], plm);
                        if constexpr (TrackWitness) {
                            if (br_lp > ws.gm_br_lp[idx]) {
                                ws.gm_br_lp[idx] = br_lp;
                                ws.gm_dag[idx] = paths.pending(parent_dag, is_tog);
                            }
                        }
                        return;
                    }
                }
                slot = (slot + 1U) & b_mask;
            }
        };

        for (std::size_t ui = 0; ui < n_par; ++ui) {
            const Key4& pkey = cur_keys[ui];
            bool no_ok = true, tog_ok = toggle_finite;
            if (!close_empty) {
                const auto ca = pm3::pm3_closure_acceptance(pkey, column, syndrome, toggle_finite);
                no_ok = ca.first; tog_ok = ca.second; if (!no_ok && !tog_ok) continue;
            }
            double no_plo, tog_plo;
            if (n_touch <= 8) {
                eval_touch(pkey, cur_plo[ui], no_ok, tog_ok, no_plo, tog_plo);
            } else {
                no_plo = cur_plo[ui]; tog_plo = no_plo;
                for (int ti = ct_beg; ti < ct_end; ++ti) {
                    const KikuchiColTouch& ct = plan.col_touches[static_cast<std::size_t>(ti)];
                    std::uint32_t pat_b = sd.touch_unopen_syn[static_cast<std::size_t>(ti)];
                    const std::uint8_t* osyn = sd.touch_open_syn.data() + static_cast<std::size_t>(ti) * 4U;
                    for (int u = 0; u < static_cast<int>(ct.n_open); ++u) {
                        const std::uint32_t bit = static_cast<std::uint32_t>(
                            (pkey.det[static_cast<std::size_t>(ct.open_slot[static_cast<std::size_t>(u)])] >>
                             ct.open_shift[static_cast<std::size_t>(u)]) & 1ULL) ^ osyn[u];
                        pat_b |= (bit << ct.open_pos[static_cast<std::size_t>(u)]);
                    }
                    const std::uint32_t pat_tog = pat_b ^ ct.tog_mask;
                    const std::uint64_t ra = reach_base[static_cast<std::size_t>(ct.table_off + 1)];
                    if (reach_prune) {
                        if (no_ok && !((ra >> pat_b) & 1ULL)) no_ok = false;
                        if (tog_ok && !((ra >> pat_tog) & 1ULL)) tog_ok = false;
                        if (!no_ok && !tog_ok) break;
                    }
                    const float* lb = logp_base + ct.logp_off; const float* la = lb + (1U << ct.n_bits); const float vb = lb[pat_b];
                    if (no_ok) no_plo += static_cast<double>(la[pat_b] - vb);
                    if (tog_ok) tog_plo += static_cast<double>(la[pat_tog] - vb);
                }
            }
            if (!no_ok && !tog_ok) continue;
            Key4 no_key;
            if (id_keys) no_key = pkey; else pm3::pm3_fill_no_child_key(no_key, pkey, column, pkey.logical);
            const double p_br = TrackWitness ? ws.cur_br_lp[ui] : 0.0;
            const std::uint32_t p_dag = TrackWitness ? ws.cur_dag[ui] : 0U;
            audit_parent=ui;
            if (no_ok) emit_h(no_key, hash_id ? cur_hashes[ui] : pm3::pm3_active4_hash_after(no_key, column, n_log), cur_plm[ui], no_plo, p_br, p_dag, false);
            if (tog_ok) {
                Key4 tk = no_key;
                logical_xor_inplace(tk.logical, column.toggle_logical, n_log);
                apply_active_toggle_to_child_active4(tk, column);
                emit_h(tk, hash_id ? (cur_hashes[ui] ^ col_dh) : pm3::pm3_active4_hash_after(tk, column, n_log), cur_plm[ui] + p_tog_lo, tog_plo, p_br + p_tog_lo, p_dag, true);
            }
        }

        const std::size_t n_gm = gm_keys.size();
        if (n_gm == 0) { result.ok = false; result.stats.no_path_count = 1; tel.wall_s = now_sec() - t_start; return result; }
        gm_scores.resize(n_gm);
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::size_t idx = 0; idx < n_gm; ++idx) {
            const double sc = gm_plm[idx] + gm_plo[idx];
            gm_scores[idx] = sc; if (sc > best_score) best_score = sc;
        }
        auto better_gm = [&](std::uint32_t a, std::uint32_t b) noexcept {
            if (gm_scores[a] != gm_scores[b]) return gm_scores[a] > gm_scores[b];
            if (gm_plm[a] != gm_plm[b]) return gm_plm[a] > gm_plm[b];
            return active4_key_less_after(gm_keys[a], gm_keys[b], column, n_log);
        };
        std::size_t n_ad = 0;
        pm3::pm3_prune_scores_histogram_exact(gm_scores.data(), n_gm, K, best_score, Delta,
            ab.surv, ab.crit_buf, ab.bin_buf, better_gm, &n_ad);
        if (n_ad > tel.max_after_delta) tel.max_after_delta = static_cast<std::uint32_t>(n_ad);
        if (K > 0 && n_ad > static_cast<std::size_t>(K)) ++tel.cap_cols;

        const std::size_t n_surv = ab.surv.size();
        if(audit){
            audit_state=none;next_mass.resize(n_surv);
            for(size_t i=0;i<n_surv;i++){
                auto k=ab.surv[i];next_mass[i]=merged_mass[k];
                if(k==audit_merged)audit_state=i;
            }
            cur_mass.swap(next_mass);
        }
        next_keys.resize(n_surv); next_hashes.resize(n_surv); next_plm.resize(n_surv); next_plo.resize(n_surv);
        if constexpr (TrackWitness) { ws.next_br_lp.resize(n_surv); ws.next_dag.resize(n_surv); }
        for (std::size_t i = 0; i < n_surv; ++i) {
            const std::uint32_t si = ab.surv[i];
            next_keys[i] = gm_keys[si]; next_hashes[i] = gm_hashes[si]; next_plm[i] = gm_plm[si]; next_plo[i] = gm_plo[si];
            if constexpr (TrackWitness) {
                // Materialize the winning branch only after merging and pruning.
                ws.next_br_lp[i] = ws.gm_br_lp[si];
                ws.next_dag[i] = paths.retain(ws.gm_dag[si], col_orig);
            }
        }
        cur_keys.swap(next_keys); cur_hashes.swap(next_hashes); cur_plm.swap(next_plm); cur_plo.swap(next_plo);
        if constexpr (TrackWitness) { ws.cur_br_lp.swap(ws.next_br_lp); ws.cur_dag.swap(ws.next_dag); }
        tel.total_post_states += n_surv;
        if (n_surv > tel.max_post_states) tel.max_post_states = static_cast<std::uint32_t>(n_surv);
    }

    std::map<LogicalMask, double> terminal_log_masses;
    std::map<LogicalMask, std::pair<double, std::uint32_t>> best_term_witness;
    for (std::size_t i = 0; i < cur_keys.size(); ++i) {
        LogicalMask lm{};
        for (int l = 0; l < n_log; ++l) lm[static_cast<std::size_t>(l)] = cur_keys[i].logical[static_cast<std::size_t>(l)];
        if(audit){
            const auto h=cur_keys[i].logical[0];
            if(audit->direction<0 || audit->direction>1 || h>=audit->masses[audit->direction].size())throw std::invalid_argument("need at most 12 logical bits and two sweeps");
            audit->masses[audit->direction][h]+=cur_mass[i];
            if(audit_state==i)audit->survivor[audit->direction]=int(h);
        }
        const double val = cur_plm[i] + phys_shift;
        auto it = terminal_log_masses.find(lm);
        if (it == terminal_log_masses.end()) terminal_log_masses.emplace(lm, val);
        else it->second = pm3::pm3_logaddexp(it->second, val);
        if constexpr (TrackWitness) {
            if (witness_out != nullptr) {
                const double bval = ws.cur_br_lp[i] + phys_shift;
                auto wit = best_term_witness.find(lm);
                if (wit == best_term_witness.end() || bval > wit->second.first) {
                    best_term_witness[lm] = {bval, ws.cur_dag[i]};
                }
            }
        }
    }
    if constexpr (TrackWitness) {
        if (witness_out != nullptr) {
            witness_out->coset_witnesses.reserve(best_term_witness.size());
            for (const auto& kv : best_term_witness) {
                pm3::PM3CosetWitness cw;
                cw.logical = kv.first;
                cw.best_branch_lp = kv.second.first;
                std::uint32_t node = kv.second.second;
                while (node != 0U) {
                    const pm3::PM3DagNode& dn = ws.dag_arena[node];
                    if (dn.orig_col >= 0) cw.toggled_orig_cols.push_back(static_cast<int>(dn.orig_col));
                    node = dn.parent;
                }
                std::sort(cw.toggled_orig_cols.begin(), cw.toggled_orig_cols.end());
                witness_out->coset_witnesses.push_back(std::move(cw));
            }
        }
    }
    result.terminal_log_masses = std::move(terminal_log_masses);
    if (!result.terminal_log_masses.empty()) {
        result.ok = true;
        double best_v = -std::numeric_limits<double>::infinity(), second_v = -std::numeric_limits<double>::infinity(), ev = -std::numeric_limits<double>::infinity();
        LogicalMask best_l{};
        for (const auto& kv : result.terminal_log_masses) {
            ev = pm3::pm3_logaddexp(ev, kv.second);
            if (kv.second > best_v) { second_v = best_v; best_v = kv.second; best_l = kv.first; }
            else if (kv.second > second_v) second_v = kv.second;
        }
        result.logical_hat = best_l; result.log_evidence = ev;
        result.terminal_top_log_mass_gap = std::isfinite(second_v) ? (best_v - second_v) : std::numeric_limits<double>::infinity();
    }
    tel.wall_s = now_sec() - t_start;
    return result;
}

inline DecodeResult dispatch_guided_v2_dp(
    const NativeModel& model, const KikuchiPlan& plan, const DualShotDataF32& sd,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome, int K, double Delta,
    bool reach_prune, bool use_fp0, bool use_fp1,
    DPTelemetry& tel, std::uint32_t& quiet_skip_cols,
    bool track_witness = false, pm3::PM3WitnessOut* witness_out = nullptr
) {
    validate_compact_model(model);
    static thread_local DPWorkspaceV2 w7ws;
    static thread_local pm3::PM3MasterWorkspace mws;
    const int mal = model.max_active_limbs;
    if (!track_witness) {
        if (model.n_logical_limbs <= 1) {
            if (mal <= 1) return decode_guided_v2_impl<1, 1, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_1, mws.ab, w7ws, tel, quiet_skip_cols);
            if (mal <= 2) return decode_guided_v2_impl<1, 2, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_2, mws.ab, w7ws, tel, quiet_skip_cols);
            if (mal <= 3) return decode_guided_v2_impl<1, 3, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_3, mws.ab, w7ws, tel, quiet_skip_cols);
            if (mal <= 4) return decode_guided_v2_impl<1, 4, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_4, mws.ab, w7ws, tel, quiet_skip_cols);
            return decode_guided_v2_impl<1, kCompactLimbs, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_8, mws.ab, w7ws, tel, quiet_skip_cols);
        }
        if (mal <= 4) return decode_guided_v2_impl<kMaxLogicalLimbs, 4, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_m_4, mws.ab, w7ws, tel, quiet_skip_cols);
        return decode_guided_v2_impl<kMaxLogicalLimbs, kCompactLimbs, false>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_m_8, mws.ab, w7ws, tel, quiet_skip_cols);
    }
    if (model.n_logical_limbs <= 1) {
        if (mal <= 1) return decode_guided_v2_impl<1, 1, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_1, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
        if (mal <= 2) return decode_guided_v2_impl<1, 2, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_2, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
        if (mal <= 3) return decode_guided_v2_impl<1, 3, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_3, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
        if (mal <= 4) return decode_guided_v2_impl<1, 4, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_4, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
        return decode_guided_v2_impl<1, kCompactLimbs, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_1_8, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
    }
    if (mal <= 4) return decode_guided_v2_impl<kMaxLogicalLimbs, 4, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_m_4, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
    return decode_guided_v2_impl<kMaxLogicalLimbs, kCompactLimbs, true>(model, plan, sd, syndrome, K, Delta, reach_prune, use_fp0, use_fp1, mws.ws_m_8, mws.ab, w7ws, tel, quiet_skip_cols, witness_out);
}

inline void merge_res_max_lb(std::map<LogicalMask, double>& acc, const DecodeResult& r) {
    if (!r.ok) return;
    for (const auto& kv : r.terminal_log_masses) {
        auto it = acc.find(kv.first);
        if (it == acc.end()) acc.emplace(kv.first, kv.second);
        else if (kv.second > it->second) it->second = kv.second;
    }
}

inline void summarize_merged_lb(
    const std::map<LogicalMask, double>& acc,
    bool& ok_out, LogicalMask& hat_out, double& ev_out, double& gap_out
) {
    ok_out = !acc.empty(); hat_out = LogicalMask{};
    ev_out = -std::numeric_limits<double>::infinity(); gap_out = std::numeric_limits<double>::infinity();
    if (!ok_out) return;
    double best_v = -std::numeric_limits<double>::infinity(), second_v = -std::numeric_limits<double>::infinity();
    for (const auto& kv : acc) {
        ev_out = pm3::pm3_logaddexp(ev_out, kv.second);
        if (kv.second > best_v) { second_v = best_v; best_v = kv.second; hat_out = kv.first; }
        else if (kv.second > second_v) second_v = kv.second;
    }
    gap_out = std::isfinite(second_v) ? (best_v - second_v) : std::numeric_limits<double>::infinity();
}

inline std::vector<std::vector<int>> parse_blocks_arg(PyObject* obj, int m) {
    std::vector<std::vector<int>> blocks;
    if (PyList_Check(obj) || PyTuple_Check(obj)) {
        PyObject* seq = PySequence_Fast(obj, "blocks must be a sequence");
        if (!seq) throw std::invalid_argument("blocks must be a sequence");
        const Py_ssize_t len = PySequence_Fast_GET_SIZE(seq);
        if (len > 0 && PyLong_Check(PySequence_Fast_GET_ITEM(seq, 0))) {
            if (len != m) { Py_DECREF(seq); throw std::invalid_argument("row_to_blk length != m"); }
            int max_b = -1;
            std::vector<int> r2b(static_cast<std::size_t>(m));
            for (int r = 0; r < m; ++r) {
                const int b = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, r)));
                if (b < 0) { Py_DECREF(seq); throw std::invalid_argument("negative block id"); }
                r2b[static_cast<std::size_t>(r)] = b;
                if (b > max_b) max_b = b;
            }
            blocks.resize(static_cast<std::size_t>(max_b + 1));
            for (int r = 0; r < m; ++r) blocks[static_cast<std::size_t>(r2b[static_cast<std::size_t>(r)])].push_back(r);
        } else {
            blocks.reserve(static_cast<std::size_t>(len));
            for (Py_ssize_t i = 0; i < len; ++i) {
                PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
                PyObject* inner = PySequence_Fast(item, "each block must be a sequence of row ints");
                if (!inner) { Py_DECREF(seq); throw std::invalid_argument("invalid inner block sequence"); }
                const Py_ssize_t bl = PySequence_Fast_GET_SIZE(inner);
                std::vector<int> bv;
                bv.reserve(static_cast<std::size_t>(bl));
                for (Py_ssize_t k = 0; k < bl; ++k) {
                    bv.push_back(static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(inner, k))));
                }
                Py_DECREF(inner);
                blocks.push_back(std::move(bv));
            }
        }
        Py_DECREF(seq);
        return blocks;
    }
    Py_buffer view{};
    if (PyObject_GetBuffer(obj, &view, PyBUF_CONTIG_RO) == 0) {
        if (view.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(m) * sizeof(std::int32_t))) {
            PyBuffer_Release(&view);
            throw std::invalid_argument("row_to_blk int32 buffer length != m");
        }
        const auto* ptr = static_cast<const std::int32_t*>(view.buf);
        int max_b = -1;
        for (int r = 0; r < m; ++r) {
            if (ptr[r] < 0) { PyBuffer_Release(&view); throw std::invalid_argument("negative block id"); }
            if (ptr[r] > max_b) max_b = ptr[r];
        }
        blocks.resize(static_cast<std::size_t>(max_b + 1));
        for (int r = 0; r < m; ++r) blocks[static_cast<std::size_t>(ptr[r])].push_back(r);
        PyBuffer_Release(&view);
        return blocks;
    }
    throw std::invalid_argument("blocks_obj must be a list of blocks or int32 row_to_blk array");
}

// ============================================================================
// 5. Python Bindings for Guided Frontier v2.0.1
// ============================================================================

inline PyObject* py_v2_make_e2w_engine(PyObject*, PyObject* args) {
    int mA = 0, nA = 0, mB = 0, nB = 0, n_limbs = 1;
    Py_buffer ba_ptr{}, ba_idx{}, ba_p{}, ba_obs{};
    Py_buffer bb_ptr{}, bb_idx{}, bb_p{};
    Py_buffer bam_ac{}, bam_bc{}, bam_p{}, bam_p1{}, bam_p0{};
    Py_buffer bbm_bc{}, bbm_ac{}, bbm_p{}, bbm_p1{}, bbm_p0{};
    Py_buffer ba_ps{}, ba_fl{}, bb_ps{}, bb_fl{};
    Py_buffer bam_p1s{}, bam_p1f{}, bam_p0s{}, bam_p0f{};
    Py_buffer bbm_p1s{}, bbm_p1f{}, bbm_p0s{}, bbm_p0f{};
    if (!PyArg_ParseTuple(
            args, "iiy*y*y*y*iiiy*y*y*y*y*y*y*y*y*y*y*y*y*|y*y*y*y*y*y*y*y*y*y*y*y*",
            &mA, &nA, &ba_ptr, &ba_idx, &ba_p, &ba_obs, &n_limbs,
            &mB, &nB, &bb_ptr, &bb_idx, &bb_p,
            &bam_ac, &bam_bc, &bam_p, &bam_p1, &bam_p0,
            &bbm_bc, &bbm_ac, &bbm_p, &bbm_p1, &bbm_p0,
            &ba_ps, &ba_fl, &bb_ps, &bb_fl,
            &bam_p1s, &bam_p1f, &bam_p0s, &bam_p0f,
            &bbm_p1s, &bbm_p1f, &bbm_p0s, &bbm_p0f)) {
        return nullptr;
    }
    auto rel = [&]() {
        PyBuffer_Release(&ba_ptr); PyBuffer_Release(&ba_idx); PyBuffer_Release(&ba_p); PyBuffer_Release(&ba_obs);
        PyBuffer_Release(&bb_ptr); PyBuffer_Release(&bb_idx); PyBuffer_Release(&bb_p);
        PyBuffer_Release(&bam_ac); PyBuffer_Release(&bam_bc); PyBuffer_Release(&bam_p);
        PyBuffer_Release(&bam_p1); PyBuffer_Release(&bam_p0);
        PyBuffer_Release(&bbm_bc); PyBuffer_Release(&bbm_ac); PyBuffer_Release(&bbm_p);
        PyBuffer_Release(&bbm_p1); PyBuffer_Release(&bbm_p0);
        if (ba_ps.obj) PyBuffer_Release(&ba_ps);
        if (ba_fl.obj) PyBuffer_Release(&ba_fl);
        if (bb_ps.obj) PyBuffer_Release(&bb_ps);
        if (bb_fl.obj) PyBuffer_Release(&bb_fl);
        if (bam_p1s.obj) PyBuffer_Release(&bam_p1s);
        if (bam_p1f.obj) PyBuffer_Release(&bam_p1f);
        if (bam_p0s.obj) PyBuffer_Release(&bam_p0s);
        if (bam_p0f.obj) PyBuffer_Release(&bam_p0f);
        if (bbm_p1s.obj) PyBuffer_Release(&bbm_p1s);
        if (bbm_p1f.obj) PyBuffer_Release(&bbm_p1f);
        if (bbm_p0s.obj) PyBuffer_Release(&bbm_p0s);
        if (bbm_p0f.obj) PyBuffer_Release(&bbm_p0f);
    };
    try {
        if (mA < 0 || nA < 0 || mB < 0 || nB < 0) throw std::invalid_argument("Invalid graph dimensions");
        if (n_limbs < 0 || n_limbs > kMaxLogicalLimbs) throw std::invalid_argument("n_limbs out of range");
        if (ba_ptr.len != static_cast<Py_ssize_t>((static_cast<std::size_t>(nA) + 1U) * sizeof(int32_t)))
            throw std::invalid_argument("D_A indptr length mismatch");
        if (ba_p.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nA) * sizeof(double)))
            throw std::invalid_argument("priors_A length mismatch");
        const auto* csc_ptrA = static_cast<const int32_t*>(ba_ptr.buf);
        const int32_t nnzA = (nA > 0) ? csc_ptrA[nA] : 0;
        if (nnzA < 0 || ba_idx.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nnzA) * sizeof(int32_t)))
            throw std::invalid_argument("D_A indices length mismatch");
        const auto* csc_idxA = static_cast<const int32_t*>(ba_idx.buf);
        for (int32_t e = 0; e < nnzA; ++e) {
            if (csc_idxA[e] < 0 || csc_idxA[e] >= mA) throw std::invalid_argument("D_A index out of range");
        }
        const std::size_t expected_obs_bytes = static_cast<std::size_t>(nA) * static_cast<std::size_t>(n_limbs) * sizeof(uint64_t);
        if (n_limbs > 0 && ba_obs.len != 0 && static_cast<std::size_t>(ba_obs.len) != expected_obs_bytes) {
            throw std::invalid_argument("obs_limbs length mismatch");
        }
        if (bb_ptr.len != static_cast<Py_ssize_t>((static_cast<std::size_t>(nB) + 1U) * sizeof(int32_t)))
            throw std::invalid_argument("D_B indptr length mismatch");
        if (bb_p.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nB) * sizeof(double)))
            throw std::invalid_argument("priors_B length mismatch");
        const auto* csc_ptrB = static_cast<const int32_t*>(bb_ptr.buf);
        const int32_t nnzB = (nB > 0) ? csc_ptrB[nB] : 0;
        if (nnzB < 0 || bb_idx.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nnzB) * sizeof(int32_t)))
            throw std::invalid_argument("D_B indices length mismatch");
        const auto* csc_idxB = static_cast<const int32_t*>(bb_idx.buf);
        for (int32_t e = 0; e < nnzB; ++e) {
            if (csc_idxB[e] < 0 || csc_idxB[e] >= mB) throw std::invalid_argument("D_B index out of range");
        }
        if (bam_ac.len < 0 || (bam_ac.len % static_cast<Py_ssize_t>(sizeof(int32_t))) != 0)
            throw std::invalid_argument("am_acol length invalid");
        const std::size_t n_am = static_cast<std::size_t>(bam_ac.len) / sizeof(int32_t);
        if (bam_bc.len != static_cast<Py_ssize_t>(n_am * sizeof(int32_t)) ||
            bam_p.len != static_cast<Py_ssize_t>(n_am * sizeof(double)) ||
            bam_p1.len != static_cast<Py_ssize_t>(n_am * sizeof(double)) ||
            bam_p0.len != static_cast<Py_ssize_t>(n_am * sizeof(double))) {
            throw std::invalid_argument("am mechanism array length mismatch");
        }
        if (bbm_bc.len < 0 || (bbm_bc.len % static_cast<Py_ssize_t>(sizeof(int32_t))) != 0)
            throw std::invalid_argument("bm_bcol length invalid");
        const std::size_t n_bm = static_cast<std::size_t>(bbm_bc.len) / sizeof(int32_t);
        if (bbm_ac.len != static_cast<Py_ssize_t>(n_bm * sizeof(int32_t)) ||
            bbm_p.len != static_cast<Py_ssize_t>(n_bm * sizeof(double)) ||
            bbm_p1.len != static_cast<Py_ssize_t>(n_bm * sizeof(double)) ||
            bbm_p0.len != static_cast<Py_ssize_t>(n_bm * sizeof(double))) {
            throw std::invalid_argument("bm mechanism array length mismatch");
        }

        const bool has_a_orient = (ba_ps.obj != nullptr && ba_fl.obj != nullptr);
        const bool has_b_orient = (bb_ps.obj != nullptr && bb_fl.obj != nullptr);
        if (has_a_orient) {
            if (ba_ps.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nA) * sizeof(double)) ||
                ba_fl.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nA))) {
                throw std::invalid_argument("priors_A_small/flip length mismatch");
            }
        }
        if (has_b_orient) {
            if (bb_ps.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nB) * sizeof(double)) ||
                bb_fl.len != static_cast<Py_ssize_t>(static_cast<std::size_t>(nB))) {
                throw std::invalid_argument("priors_B_small/flip length mismatch");
            }
        }

        auto eng = std::make_unique<SimpleE2WEngine>();
        eng->gA.init_from_csc(
            mA, nA, csc_ptrA, csc_idxA,
            static_cast<const double*>(ba_p.buf),
            (n_limbs > 0 && ba_obs.len > 0) ? static_cast<const uint64_t*>(ba_obs.buf) : nullptr,
            n_limbs,
            has_a_orient ? static_cast<const double*>(ba_ps.buf) : nullptr,
            has_a_orient ? static_cast<const uint8_t*>(ba_fl.buf) : nullptr
        );
        eng->gB.init_from_csc(
            mB, nB, csc_ptrB, csc_idxB,
            static_cast<const double*>(bb_p.buf), nullptr, 0,
            has_b_orient ? static_cast<const double*>(bb_ps.buf) : nullptr,
            has_b_orient ? static_cast<const uint8_t*>(bb_fl.buf) : nullptr
        );
        eng->am_acol.assign(static_cast<const int32_t*>(bam_ac.buf), static_cast<const int32_t*>(bam_ac.buf) + n_am);
        eng->am_bcol.assign(static_cast<const int32_t*>(bam_bc.buf), static_cast<const int32_t*>(bam_bc.buf) + n_am);
        for (std::size_t i = 0; i < n_am; ++i) {
            if (eng->am_acol[i] < 0 || eng->am_acol[i] >= nA || eng->am_bcol[i] < -1 || eng->am_bcol[i] >= nB)
                throw std::invalid_argument("am column index out of range");
        }
        eng->am_p.assign(static_cast<const double*>(bam_p.buf), static_cast<const double*>(bam_p.buf) + n_am);
        eng->am_p_eb1.assign(static_cast<const double*>(bam_p1.buf), static_cast<const double*>(bam_p1.buf) + n_am);
        eng->am_p_eb0.assign(static_cast<const double*>(bam_p0.buf), static_cast<const double*>(bam_p0.buf) + n_am);
        eng->bm_bcol.assign(static_cast<const int32_t*>(bbm_bc.buf), static_cast<const int32_t*>(bbm_bc.buf) + n_bm);
        eng->bm_acol.assign(static_cast<const int32_t*>(bbm_ac.buf), static_cast<const int32_t*>(bbm_ac.buf) + n_bm);
        for (std::size_t i = 0; i < n_bm; ++i) {
            if (eng->bm_bcol[i] < 0 || eng->bm_bcol[i] >= nB || eng->bm_acol[i] < -1 || eng->bm_acol[i] >= nA)
                throw std::invalid_argument("bm column index out of range");
        }
        eng->bm_p.assign(static_cast<const double*>(bbm_p.buf), static_cast<const double*>(bbm_p.buf) + n_bm);
        eng->bm_p_ea1.assign(static_cast<const double*>(bbm_p1.buf), static_cast<const double*>(bbm_p1.buf) + n_bm);
        eng->bm_p_ea0.assign(static_cast<const double*>(bbm_p0.buf), static_cast<const double*>(bbm_p0.buf) + n_bm);
        if (bam_p1s.obj && bam_p1f.obj && bam_p0s.obj && bam_p0f.obj) {
            if (bam_p1s.len != static_cast<Py_ssize_t>(n_am * sizeof(double)) ||
                bam_p1f.len != static_cast<Py_ssize_t>(n_am) ||
                bam_p0s.len != static_cast<Py_ssize_t>(n_am * sizeof(double)) ||
                bam_p0f.len != static_cast<Py_ssize_t>(n_am)) {
                throw std::invalid_argument("am oriented conditional array length mismatch");
            }
            eng->am_p_eb1_small.assign(static_cast<const double*>(bam_p1s.buf), static_cast<const double*>(bam_p1s.buf) + n_am);
            eng->am_p_eb1_flip.assign(static_cast<const uint8_t*>(bam_p1f.buf), static_cast<const uint8_t*>(bam_p1f.buf) + n_am);
            eng->am_p_eb0_small.assign(static_cast<const double*>(bam_p0s.buf), static_cast<const double*>(bam_p0s.buf) + n_am);
            eng->am_p_eb0_flip.assign(static_cast<const uint8_t*>(bam_p0f.buf), static_cast<const uint8_t*>(bam_p0f.buf) + n_am);
        }
        if (bbm_p1s.obj && bbm_p1f.obj && bbm_p0s.obj && bbm_p0f.obj) {
            if (bbm_p1s.len != static_cast<Py_ssize_t>(n_bm * sizeof(double)) ||
                bbm_p1f.len != static_cast<Py_ssize_t>(n_bm) ||
                bbm_p0s.len != static_cast<Py_ssize_t>(n_bm * sizeof(double)) ||
                bbm_p0f.len != static_cast<Py_ssize_t>(n_bm)) {
                throw std::invalid_argument("bm oriented conditional array length mismatch");
            }
            eng->bm_p_ea1_small.assign(static_cast<const double*>(bbm_p1s.buf), static_cast<const double*>(bbm_p1s.buf) + n_bm);
            eng->bm_p_ea1_flip.assign(static_cast<const uint8_t*>(bbm_p1f.buf), static_cast<const uint8_t*>(bbm_p1f.buf) + n_bm);
            eng->bm_p_ea0_small.assign(static_cast<const double*>(bbm_p0s.buf), static_cast<const double*>(bbm_p0s.buf) + n_bm);
            eng->bm_p_ea0_flip.assign(static_cast<const uint8_t*>(bbm_p0f.buf), static_cast<const uint8_t*>(bbm_p0f.buf) + n_bm);
        }
        eng->build_sparse_indices();
        rel();
        return PyCapsule_New(eng.release(), kSimpE2WCapName, destroy_simple_e2w);
    } catch (const std::exception& err) {
        rel(); PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

inline PyObject* py_v2_make_kikuchi_plan(PyObject*, PyObject* args) {
    PyObject *model_cap = nullptr, *eng_cap = Py_None, *blocks_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &model_cap, &eng_cap, &blocks_obj)) return nullptr;
    try {
        DualGuidedModel* handle = guided_from_capsule(model_cap);
        const FastBP* bp = (eng_cap != Py_None) ? &coupled_from_capsule(eng_cap)->bp_A : nullptr;
        auto blocks = parse_blocks_arg(blocks_obj, handle->model->num_detectors);
        auto plan = build_kikuchi_plan(*handle->model, bp, blocks);
        return PyCapsule_New(plan.release(), kKikuchiPlanCapName, destroy_kikuchi_plan);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

inline PyObject* py_v2_make_kikuchi_remap(PyObject*, PyObject* args) {
    PyObject *src_cap = nullptr, *dst_cap = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &src_cap, &dst_cap)) return nullptr;
    try {
        const KikuchiPlan* sp = kikuchi_plan_from_capsule(src_cap);
        const KikuchiPlan* dp = kikuchi_plan_from_capsule(dst_cap);
        auto rm = build_kikuchi_remap(*sp, *dp);
        return PyCapsule_New(rm.release(), kKikuchiRemapCapName, destroy_kikuchi_remap);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

inline PyObject* py_v2_stage0_screen(PyObject*, PyObject* args) {
    PyObject* cap = nullptr; Py_buffer b_sa{}, b_sb{};
    double m_screen = 1.5, ms_scale = 0.875, l_ext_clip = 11.512925464970229;
    int b_iters = 28, a_iters = 20, stall_limit = 6, polish_iters = 3, require_b_conv = 0, use_comp = 1, return_error = 0;
    if (!PyArg_ParseTuple(
            args, "Oy*y*|diiiiddiii",
            &cap, &b_sa, &b_sb, &m_screen,
            &b_iters, &a_iters, &stall_limit, &polish_iters,
            &ms_scale, &l_ext_clip, &require_b_conv, &use_comp, &return_error)) {
        return nullptr;
    }
    try {
        SimpleE2WEngine* eng = simple_e2w_from_capsule(cap);
        if (b_sa.len != static_cast<Py_ssize_t>(eng->gA.m) || b_sb.len != static_cast<Py_ssize_t>(eng->gB.m)) {
            PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
            PyErr_SetString(PyExc_ValueError, "sa/sb syndrome length mismatch");
            return nullptr;
        }
        SimpleE2WEngine::MinimalStage0Out out;
        {
            Py_BEGIN_ALLOW_THREADS
            out = eng->stage0_minimal_screen(
                static_cast<const uint8_t*>(b_sa.buf), static_cast<const uint8_t*>(b_sb.buf),
                m_screen, b_iters, a_iters, stall_limit, polish_iters,
                static_cast<float>(ms_scale), l_ext_clip, require_b_conv, use_comp, return_error
            );
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
        PyObject* hat_obj = (eng->gA.n_log_limbs > 0)
            ? logical_to_pylong(out.hat, eng->gA.n_log_limbs)
            : PyLong_FromLong(0);
        PyObject* dct = Py_BuildValue(
            "{s:i,s:i,s:i,s:N,s:d,s:d}",
            "stage0_acc", out.stage0_acc,
            "b_conv", out.b_conv,
            "s0_bp_sweeps", out.s0_bp_sweeps,
            "hat", hat_obj,
            "stage0_margin", static_cast<double>(out.stage0_margin),
            "wall_s", out.wall_s
        );
        if (!dct) return nullptr;
        if (return_error != 0) {
            PyObject* eh_b = PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(out.e_hat.data()),
                static_cast<Py_ssize_t>(out.e_hat.size())
            );
            if (!eh_b || PyDict_SetItemString(dct, "e_hat_bytes", eh_b) != 0) {
                Py_XDECREF(eh_b); Py_DECREF(dct); return nullptr;
            }
            Py_DECREF(eh_b);
        }
        return dct;
    } catch (const std::exception& err) {
        PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

inline PyObject* py_v2_condition(PyObject*, PyObject* args) {
    PyObject* cap = nullptr; Py_buffer b_sa{}, b_sb{};
    int mode = 2, iters = 20, return_flip = 0;
    double rho = 1.0, l_ext_clip = 11.512925464970229, q_thresh = 1e-7;
    if (!PyArg_ParseTuple(
            args, "Oy*y*|iidddi",
            &cap, &b_sa, &b_sb, &mode, &iters, &rho, &l_ext_clip, &q_thresh, &return_flip)) {
        return nullptr;
    }
    if (mode != 0 && mode != 1 && mode != 2) {
        PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
        PyErr_SetString(PyExc_ValueError, "mode must be 0 (marginal), 1 (1W), or 2 (E2W)");
        return nullptr;
    }
    try {
        SimpleE2WEngine* eng = simple_e2w_from_capsule(cap);
        if (b_sa.len != static_cast<Py_ssize_t>(eng->gA.m) || b_sb.len != static_cast<Py_ssize_t>(eng->gB.m)) {
            PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
            PyErr_SetString(PyExc_ValueError, "sa/sb syndrome length mismatch");
            return nullptr;
        }
        SimpleE2WEngine::MinimalCondOut out;
        {
            Py_BEGIN_ALLOW_THREADS
            out = eng->condition_minimal(
                static_cast<const uint8_t*>(b_sa.buf), static_cast<const uint8_t*>(b_sb.buf),
                mode, iters, static_cast<float>(rho), l_ext_clip, q_thresh, return_flip
            );
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
        PyObject* p1_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.p1.data()), static_cast<Py_ssize_t>(out.p1.size() * sizeof(double)));
        PyObject* s1_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(out.s1.data()), static_cast<Py_ssize_t>(out.s1.size()));
        PyObject* off_obj = (eng->gA.n_log_limbs > 0)
            ? logical_to_pylong(out.off, eng->gA.n_log_limbs)
            : PyLong_FromLong(0);
        PyObject* dct = Py_BuildValue(
            "{s:i,s:i,s:i,s:i,s:i,s:i,s:d,s:N,s:d,s:N,s:N}",
            "b_conv", out.b_conv,
            "a_iters", out.a_iters,
            "b_iters", out.b_iters,
            "s1_bp_sweeps", out.s1_bp_sweeps,
            "s1_nonzero", out.s1_nonzero,
            "sb_inconsistent", out.sb_inconsistent,
            "min_l0", static_cast<double>(out.min_l0),
            "off", off_obj,
            "wall_s", out.wall_s,
            "p1_bytes", p1_b,
            "s1_bytes", s1_b
        );
        if (!dct) return nullptr;
        if (return_flip != 0) {
            PyObject* fl_b = PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(out.flip.data()),
                static_cast<Py_ssize_t>(out.flip.size())
            );
            if (!fl_b || PyDict_SetItemString(dct, "flip_bytes", fl_b) != 0) {
                Py_XDECREF(fl_b); Py_DECREF(dct); return nullptr;
            }
            Py_DECREF(fl_b);
        }
        return dct;
    } catch (const std::exception& err) {
        PyBuffer_Release(&b_sa); PyBuffer_Release(&b_sb);
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

inline PyObject* py_v2_check_helper_constraints(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    Py_buffer b_sb{};
    if (!PyArg_ParseTuple(args, "Oy*", &cap, &b_sb)) {
        return nullptr;
    }
    try {
        SimpleE2WEngine* eng = simple_e2w_from_capsule(cap);
        if (b_sb.len != static_cast<Py_ssize_t>(eng->gB.m)) {
            PyBuffer_Release(&b_sb);
            PyErr_SetString(PyExc_ValueError, "sb syndrome length mismatch");
            return nullptr;
        }
        std::pair<bool, bool> res;
        {
            Py_BEGIN_ALLOW_THREADS
            res = eng->check_helper_constraints(static_cast<const uint8_t*>(b_sb.buf));
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&b_sb);
        return Py_BuildValue("(OO)", res.first ? Py_True : Py_False, res.second ? Py_True : Py_False);
    } catch (const std::exception& err) {
        PyBuffer_Release(&b_sb);
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

inline PyObject* py_v2_map_one_way_oriented(PyObject*, PyObject* args) {
    PyObject *cap = nullptr, *qb_obj = Py_None;
    Py_buffer b_sb{};
    if (!PyArg_ParseTuple(args, "Oy*|O", &cap, &b_sb, &qb_obj)) {
        return nullptr;
    }
    Py_buffer b_qb{};
    bool has_qb = false;
    if (qb_obj != Py_None) {
        if (PyObject_GetBuffer(qb_obj, &b_qb, PyBUF_SIMPLE) != 0) {
            PyBuffer_Release(&b_sb);
            return nullptr;
        }
        has_qb = true;
    }
    try {
        SimpleE2WEngine* eng = simple_e2w_from_capsule(cap);
        if (b_sb.len != static_cast<Py_ssize_t>(eng->gB.m)) {
            PyBuffer_Release(&b_sb);
            if (has_qb) PyBuffer_Release(&b_qb);
            PyErr_SetString(PyExc_ValueError, "sb syndrome length mismatch");
            return nullptr;
        }
        if (has_qb && b_qb.len != static_cast<Py_ssize_t>(eng->gB.n * sizeof(double))) {
            PyBuffer_Release(&b_sb);
            PyBuffer_Release(&b_qb);
            PyErr_SetString(PyExc_ValueError, "qb posterior length mismatch");
            return nullptr;
        }
        std::vector<double> out_small;
        std::vector<uint8_t> out_flip;
        bool ok = true;
        {
            Py_BEGIN_ALLOW_THREADS
            ok = eng->map_one_way_oriented(
                static_cast<const uint8_t*>(b_sb.buf),
                has_qb ? static_cast<const double*>(b_qb.buf) : nullptr,
                out_small,
                out_flip
            );
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&b_sb);
        if (has_qb) PyBuffer_Release(&b_qb);
        PyObject* ps_b = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(out_small.data()),
            static_cast<Py_ssize_t>(out_small.size() * sizeof(double))
        );
        PyObject* pf_b = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(out_flip.data()),
            static_cast<Py_ssize_t>(out_flip.size())
        );
        if (!ps_b || !pf_b) {
            Py_XDECREF(ps_b);
            Py_XDECREF(pf_b);
            return nullptr;
        }
        return Py_BuildValue("(NNO)", ps_b, pf_b, ok ? Py_True : Py_False);
    } catch (const std::exception& err) {
        PyBuffer_Release(&b_sb);
        if (has_qb) PyBuffer_Release(&b_qb);
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

inline PyObject* py_v2_decode_frontier(PyObject*, PyObject* args) {
    PyObject *hf_cap = nullptr, *pf_cap = nullptr, *hr0_cap = nullptr, *pr0_cap = nullptr;
    PyObject *rm_cap = nullptr, *eng_cap = nullptr;
    PyObject *phys_obj = nullptr, *syn_obj = nullptr;
    int K = 8192, init_iters = 24, use_fp0 = 1, use_fp1 = 1, K2_cap = 0, K3_cap = 0, exclude_block_msgs = 1, return_error = 0;
    double d1 = 13.0, d2 = 22.0, d3 = 0.0;
    double sp_rho = 0.85, clip_conv = 12.0, clip_patch = 8.0;
    double beta = 0.75, q_max = 1.0, q_min_mult = 1.0;

    PyObject *track=Py_None;
    TrackAudit audit;
    int audit_bits=12;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOO|idddiddddddiiiiiiOi",
            &hf_cap, &pf_cap, &hr0_cap, &pr0_cap, &rm_cap, &eng_cap, &phys_obj, &syn_obj,
            &K, &d1, &d2, &d3, &init_iters,
            &sp_rho, &clip_conv, &clip_patch, &beta, &q_max, &q_min_mult,
            &use_fp0, &use_fp1, &K2_cap, &K3_cap, &exclude_block_msgs, &return_error,&track,&audit_bits)) {
        return nullptr;
    }

    try {
        const DualGuidedModel* hf = guided_from_capsule(hf_cap);
        const KikuchiPlan* pf = kikuchi_plan_from_capsule(pf_cap);
        const DualGuidedModel* hr0 = guided_from_capsule(hr0_cap);
        const KikuchiPlan* pr0 = kikuchi_plan_from_capsule(pr0_cap);
        const KikuchiPlanRemap* rm = kikuchi_remap_from_capsule(rm_cap);
        const CoupledEngine* eng = coupled_from_capsule(eng_cap);
        DoubleSpanOwner phys_span; ByteSpanOwner syn_span;
        phys_span.parse(phys_obj, "phys_probs", true);
        syn_span.parse(syn_obj, static_cast<std::size_t>(hf->model->num_detectors), "syndrome");
        const auto syndrome = parse_syndrome_bytes(syn_span.ptr, hf->model->num_detectors);

        if(track!=Py_None) {
            if(!PyBytes_Check(track)||static_cast<size_t>(PyBytes_GET_SIZE(track))!=phys_span.size || d2!=0 || d3!=0)
                throw std::invalid_argument("audit needs one binary byte per GF column, one sweep per direction");
            audit.sample=reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(track));
            audit.n=phys_span.size;audit.prior=phys_span.ptr;
            if(audit_bits<0 || audit_bits>12)throw std::invalid_argument("Invalid audit frame width");
            for(auto &m:audit.masses)m.resize(1U << audit_bits,0.0L);
        }
        AuditGuard guard(track==Py_None?nullptr:&audit);
        const double t_all = now_sec();
        MinimalCavityOut cav;
        std::map<LogicalMask, double> acc;
        std::map<LogicalMask, pm3::PM3CosetWitness> best_wit_by_lm;
        std::vector<std::uint8_t> e_hat;
        bool ok_m = false; LogicalMask hat_m{};
        double ev_m = -std::numeric_limits<double>::infinity(), gap_m = std::numeric_limits<double>::infinity();
        std::uint64_t total_tr = 0ULL;
        std::uint32_t total_cap = 0U, max_ad = 0U, total_qskips = 0U;
        int stages_run = 0;
        std::exception_ptr failure;

        {
            Py_BEGIN_ALLOW_THREADS
            try {
                if (hf->model->columns.empty()) {
                    bool all_zero = true;
                    for (int r = 0; r < hf->model->num_detectors; ++r) {
                        if (syn_span.ptr[r]) { all_zero = false; break; }
                    }
                    if (all_zero) {
                        ok_m = true;
                        ev_m = 0.0;
                        gap_m = std::numeric_limits<double>::infinity();
                        acc.emplace(LogicalMask{}, 0.0);
                    }
                } else {
                    extract_untilted_cavity_A(
                        *pf, eng->bp_A, syn_span.ptr, phys_span.ptr,
                        init_iters, static_cast<float>(sp_rho),
                        static_cast<float>(clip_conv), static_cast<float>(clip_patch), cav,
                        exclude_block_msgs != 0
                    );

                    DualShotDataF32 sdf, sdr0;
                    prepare_cav_shot_v2(*pf, *hf->model, phys_span.ptr, syn_span.ptr, cav.cav_ext, beta, q_max, q_min_mult, sdf);
                    std::vector<float> cav_r0;
                    apply_kikuchi_remap(*rm, cav.cav_ext, cav_r0);
                    prepare_cav_shot_v2(*pr0, *hr0->model, phys_span.ptr, syn_span.ptr, cav_r0, beta, q_max, q_min_mult, sdr0);

                    bool any_cap_hit = false;
                    const bool want_wit = (return_error != 0);
                    auto run_sweep = [&](const NativeModel& m_ref, const KikuchiPlan& pm, const DualShotDataF32& sdx, int Kx, double Dx, std::uint32_t& cap_out) {
                        DPTelemetry tel; std::uint32_t qs = 0U;
                        pm3::PM3WitnessOut wout;
                        DecodeResult r = dispatch_guided_v2_dp(
                            m_ref, pm, sdx, syndrome, Kx, Dx, true, use_fp0 != 0, use_fp1 != 0,
                            tel, qs, want_wit, want_wit ? &wout : nullptr
                        );
                        audit.direction++;
                        cap_out = tel.cap_cols;
                        total_tr += tel.transition_evals;
                        total_cap += tel.cap_cols;
                        if (tel.cap_cols > 0) any_cap_hit = true;
                        if (tel.max_after_delta > max_ad) max_ad = tel.max_after_delta;
                        total_qskips += qs;
                        merge_res_max_lb(acc, r);
                        summarize_merged_lb(acc, ok_m, hat_m, ev_m, gap_m);
                        if (want_wit && r.ok) {
                            for (auto& cw : wout.coset_witnesses) {
                                auto it = best_wit_by_lm.find(cw.logical);
                                if (it == best_wit_by_lm.end() || cw.best_branch_lp > it->second.best_branch_lp) {
                                    best_wit_by_lm[cw.logical] = std::move(cw);
                                }
                            }
                        }
                    };

                    stages_run = 1;
                    std::uint32_t c1f = 0U, c1r = 0U;
                    run_sweep(*hf->model, *pf, sdf, K, d1, c1f);
                    run_sweep(*hr0->model, *pr0, sdr0, K, d1, c1r);
                    const bool r1_cap = (c1f > 0U) || (c1r > 0U);

                    if (!ok_m && d2 > d1) {
                        stages_run = 2;
                        const int k2_use = (K2_cap > 0) ? K2_cap : (2 * K);
                        const int K2 = (K > 0 && r1_cap) ? k2_use : K;
                        std::uint32_t c2f = 0U, c2r = 0U;
                        run_sweep(*hf->model, *pf, sdf, K2, d2, c2f);
                        if (!ok_m || c2f > 0U) {
                            run_sweep(*hr0->model, *pr0, sdr0, K2, d2, c2r);
                        }
                    }

                    if (!ok_m && d3 > d2 && d3 > d1) {
                        stages_run = 3;
                        const int k3_use = (K3_cap > 0) ? K3_cap : ((K2_cap > 0) ? K2_cap : (2 * K));
                        const int K3 = (K > 0 && any_cap_hit) ? k3_use : K;
                        std::uint32_t c3f = 0U, c3r = 0U;
                        run_sweep(*hf->model, *pf, sdf, K3, d3, c3f);
                        if (!ok_m || c3f > 0U) {
                            run_sweep(*hr0->model, *pr0, sdr0, K3, d3, c3r);
                        }
                    }
                }
                if (return_error != 0) {
                    const std::size_t n_phys = phys_span.size;
                    e_hat.assign(n_phys, 0U);
                    if (ok_m && !hf->model->columns.empty()) {
                        auto wit = best_wit_by_lm.find(hat_m);
                        if (wit != best_wit_by_lm.end()) {
                            for (int c : wit->second.toggled_orig_cols) {
                                if (c >= 0 && static_cast<std::size_t>(c) < n_phys) {
                                    e_hat[static_cast<std::size_t>(c)] ^= 1U;
                                }
                            }
                        }
                    }
                }
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);

        const double wall_s = now_sec() - t_all;
        const int n_log_limbs = hf->model->n_logical_limbs;
        PyObject* clist = PyList_New(static_cast<Py_ssize_t>(acc.size()));
        if (!clist) return nullptr;
        Py_ssize_t idx = 0;
        for (const auto& kv : acc) {
            PyObject* tup = PyTuple_New(2);
            if (!tup) { Py_DECREF(clist); return nullptr; }
            PyObject* k_obj = logical_to_pylong(kv.first, n_log_limbs);
            PyObject* v_obj = PyFloat_FromDouble(kv.second);
            if (!k_obj || !v_obj) {
                Py_XDECREF(k_obj); Py_XDECREF(v_obj); Py_DECREF(tup); Py_DECREF(clist);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, 0, k_obj);
            PyTuple_SET_ITEM(tup, 1, v_obj);
            PyList_SET_ITEM(clist, idx++, tup);
        }
        PyObject* hat_obj = ok_m ? logical_to_pylong(hat_m, n_log_limbs) : PyLong_FromLong(-1);
        if (!hat_obj) { Py_DECREF(clist); return nullptr; }
        PyObject* dct = Py_BuildValue(
            "{s:i,s:N,s:d,s:d,s:N,s:i,s:K,s:I,s:I,s:i,s:i,s:I,s:d,s:d,s:i}",
            "ok", ok_m ? 1 : 0, "hat", hat_obj, "log_evidence", ev_m, "gap", gap_m,
            "classes", clist, "n_classes", static_cast<int>(acc.size()),
            "transitions", static_cast<unsigned long long>(total_tr),
            "cap_cols", total_cap, "max_after_delta", max_ad,
            "init_conv", cav.init_conv, "cav_sweeps", cav.sweeps_run,
            "dp_quiet_skips", total_qskips, "wall_s", wall_s, "bp_s", cav.bp_s,
            "stages_run", stages_run
        );
        if (!dct) return nullptr;
        if (return_error != 0) {
            PyObject* eh_b = PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(e_hat.data()),
                static_cast<Py_ssize_t>(e_hat.size())
            );
            if (!eh_b || PyDict_SetItemString(dct, "e_hat_bytes", eh_b) != 0) {
                Py_XDECREF(eh_b); Py_DECREF(dct); return nullptr;
            }
            Py_DECREF(eh_b);
            // Optional instrumented build, December 2026. Emit deterministic
            // representatives for every reached coset, independent of the tag.
            PyObject* pairs=PyDict_New();
            if(!pairs){Py_DECREF(dct);return nullptr;}
            for(const auto& kv:best_wit_by_lm){
                PyObject* label=logical_to_pylong(kv.first,n_log_limbs);
                const auto& col=kv.second.toggled_orig_cols;
                PyObject* js=PyList_New(static_cast<Py_ssize_t>(col.size()));
                if(!label||!js){Py_XDECREF(label);Py_XDECREF(js);Py_DECREF(pairs);Py_DECREF(dct);return nullptr;}
                for(std::size_t ti=0;ti<col.size();++ti){
                    PyObject* item=PyLong_FromLong(col[ti]);
                    if(!item){Py_DECREF(label);Py_DECREF(js);Py_DECREF(pairs);Py_DECREF(dct);return nullptr;}
                    PyList_SET_ITEM(js,ti,item);
                }
                int esc=PyDict_SetItem(pairs,label,js);
                Py_DECREF(label);Py_DECREF(js);
                if(esc){Py_DECREF(pairs);Py_DECREF(dct);return nullptr;}
            }
            int esc=PyDict_SetItemString(dct,"reps",pairs);Py_DECREF(pairs);
            if(esc){Py_DECREF(dct);return nullptr;}
        }
        if(track!=Py_None) {
            // Scale before casting to double, including both directions together.
            // Return the common log-scale separately so absolute weights can be checked.
            long double scale=0;
            const size_t count=audit.masses[0].size();
            for(const auto &m:audit.masses) for(const auto &value:m){
                if(!std::isfinite(value)||value<0){Py_DECREF(dct);throw std::invalid_argument("Invalid retained mass");}
                scale=std::max(scale,value);
            }
            if(!std::isfinite(scale)){Py_DECREF(dct);throw std::invalid_argument("audit mass overflow");}
            if(scale==0)scale=1;
            std::vector<double> scaled(count*2);
            for(int b=0;b<2;++b)for(size_t u=0;u<count;++u)
                scaled[b*count+u]=static_cast<double>(audit.masses[b][u]/scale);
            auto obj=Py_BuildValue("(y#iid)",reinterpret_cast<const char*>(scaled.data()),
                static_cast<Py_ssize_t>(scaled.size()*sizeof(double)),
                audit.survivor[0],audit.survivor[1],static_cast<double>(std::log(scale)));
            if(!obj||PyDict_SetItemString(dct,"audit",obj)<0){Py_XDECREF(obj);Py_DECREF(dct);return nullptr;}
            Py_DECREF(obj);
        }
        return dct;
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

// Single-sweep diagnostic endpoint for exactness & Theorem 1' box unit tests
inline PyObject* py_v2_decode_single(PyObject*, PyObject* args) {
    PyObject *hf_cap = nullptr, *pf_cap = nullptr, *eng_cap = nullptr, *phys_obj = nullptr, *syn_obj = nullptr;
    int K = 8192, run_bp = 1, init_iters = 24, reach_prune = 1, use_fp0 = 1, use_fp1 = 1, exclude_block_msgs = 1;
    double Delta = 13.0, sp_rho = 0.85, clip_conv = 12.0, clip_patch = 8.0;
    double beta = 0.75, q_max = 1.0, q_min_mult = 1.0;

    if (!PyArg_ParseTuple(
            args, "OOOOO|idiiddddddiiii",
            &hf_cap, &pf_cap, &eng_cap, &phys_obj, &syn_obj,
            &K, &Delta, &run_bp, &init_iters,
            &sp_rho, &clip_conv, &clip_patch, &beta, &q_max, &q_min_mult,
            &reach_prune, &use_fp0, &use_fp1, &exclude_block_msgs)) {
        return nullptr;
    }

    try {
        const DualGuidedModel* hf = guided_from_capsule(hf_cap);
        const KikuchiPlan* pf = kikuchi_plan_from_capsule(pf_cap);
        const CoupledEngine* eng = coupled_from_capsule(eng_cap);
        DoubleSpanOwner phys_span; ByteSpanOwner syn_span;
        phys_span.parse(phys_obj, "phys_probs", true);
        syn_span.parse(syn_obj, static_cast<std::size_t>(hf->model->num_detectors), "syndrome");
        const auto syndrome = parse_syndrome_bytes(syn_span.ptr, hf->model->num_detectors);

        const double t0 = now_sec();
        MinimalCavityOut cav;
        std::vector<float> q_out;
        DecodeResult res;
        DPTelemetry tel;
        std::uint32_t qskip = 0U;
        std::exception_ptr failure;
        {
            Py_BEGIN_ALLOW_THREADS
            try {
                if (run_bp != 0) {
                    extract_untilted_cavity_A(
                        *pf, eng->bp_A, syn_span.ptr, phys_span.ptr,
                        init_iters, static_cast<float>(sp_rho),
                        static_cast<float>(clip_conv), static_cast<float>(clip_patch), cav,
                        exclude_block_msgs != 0
                    );
                } else {
                    cav.cav_ext.assign(static_cast<std::size_t>(pf->total_occ), 0.0f);
                }
                DualShotDataF32 sd;
                prepare_cav_shot_v2(*pf, *hf->model, phys_span.ptr, syn_span.ptr, cav.cav_ext, beta, q_max, q_min_mult, sd, &q_out);
                res = dispatch_guided_v2_dp(*hf->model, *pf, sd, syndrome, K, Delta, reach_prune != 0, use_fp0 != 0, use_fp1 != 0, tel, qskip);
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);
        const double wall_s = now_sec() - t0;
        const int n_log_limbs = hf->model->n_logical_limbs;
        PyObject* clist = PyList_New(static_cast<Py_ssize_t>(res.terminal_log_masses.size()));
        if (!clist) return nullptr;
        Py_ssize_t idx = 0;
        for (const auto& kv : res.terminal_log_masses) {
            PyObject* tup = PyTuple_New(2);
            if (!tup) { Py_DECREF(clist); return nullptr; }
            PyObject* k_obj = logical_to_pylong(kv.first, n_log_limbs);
            PyObject* v_obj = PyFloat_FromDouble(kv.second);
            if (!k_obj || !v_obj) {
                Py_XDECREF(k_obj); Py_XDECREF(v_obj); Py_DECREF(tup); Py_DECREF(clist);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, 0, k_obj);
            PyTuple_SET_ITEM(tup, 1, v_obj);
            PyList_SET_ITEM(clist, idx++, tup);
        }
        PyObject* hat_obj = res.ok ? logical_to_pylong(res.logical_hat, n_log_limbs) : PyLong_FromLong(-1);
        if (!hat_obj) { Py_DECREF(clist); return nullptr; }
        PyObject* q_b = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(q_out.data()), static_cast<Py_ssize_t>(q_out.size() * sizeof(float)));
        if (!q_b) { Py_DECREF(hat_obj); Py_DECREF(clist); return nullptr; }
        return Py_BuildValue(
            "{s:i,s:N,s:d,s:d,s:N,s:K,s:K,s:I,s:I,s:I,s:I,s:d,s:d,s:N}",
            "ok", res.ok ? 1 : 0, "hat", hat_obj,
            "log_evidence", res.log_evidence, "gap", res.terminal_top_log_mass_gap,
            "classes", clist, "transitions", static_cast<unsigned long long>(tel.transition_evals),
            "total_post_states", static_cast<unsigned long long>(tel.total_post_states),
            "processed_cols", tel.processed_cols,
            "cap_cols", tel.cap_cols, "max_after_delta", tel.max_after_delta,
            "dp_quiet_skips", qskip, "wall_s", wall_s, "bp_s", cav.bp_s, "q_bytes", q_b
        );
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what()); return nullptr;
    }
}

}  // namespace gf_v2
