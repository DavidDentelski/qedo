// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// ============================================================================
// Guided Pure-Mass Frontier Native Extension (`guided_frontier._native`)
//
// Combines:
//   1. Portable SoA pure-mass coset-summation engine (`puremass_v3_core.hpp`)
//      with linear dual-CRC64 hashing, lazy K=1 fast path, quiet-column skip,
//      and optional zero-overhead witness tracking.
//   2. One-way sector conditioning (`s_B -> p_A(s_B)`),
//      target-only marginal `-XZ` decoding (`one_way_mode < 0`), fast C++ BP
//      screening, 8-lane lockstep `f32` Relay-BP rescue (arbitrary `m` and
//      arbitrary check degree), exact binary complementation, and strict
//      physical-prior guide clipping `q_j in [p_j, 1/2]`.
//   3. Multi-stage `(K, Delta)` escalation with unified coset log-mass margin
//      reporting so `return_risk=True` and `return_risk=False` execute the
//      exact same guided decoder.
// ============================================================================

#define PyInit__correlated_xz_frontier_native PyInit__correlated_xz_frontier_native_internal
#include "_correlated_xz_frontier_native.cpp"
#undef PyInit__correlated_xz_frontier_native

#include "puremass_v3_core.hpp"
#include "guided_v2_core.hpp"
#include <cstring>
#include <iterator>
#include <limits>

namespace {

inline bool sa_is_all_zero_bytes(const unsigned char* ptr, int len) noexcept {
    const int m64 = len >> 3;
    for (int i = 0; i < m64; ++i) {
        std::uint64_t w = 0ULL;
        std::memcpy(&w, ptr + (static_cast<std::size_t>(i) << 3), sizeof(w));
        if (w != 0ULL) return false;
    }
    for (int r = m64 << 3; r < len; ++r) {
        if (ptr[r] != 0U) return false;
    }
    return true;
}

// ============================================================================
// 1. Capsule Destructor Hygiene (`PM3HandleCache` + `CoupledWorkspace`)
// ============================================================================

void pm3_corr_guided_destructor_v3(PyObject* capsule) {
    void* raw = PyCapsule_GetPointer(capsule, "dw_guided_dense_model");
    if (raw != nullptr) {
        pm3::erase_pm3_cache(static_cast<const DualGuidedModel*>(raw));
    } else {
        PyErr_Clear();
    }
    corr_guided_destructor(capsule);
}

PyObject* py_make_corr_guided_model_v3(PyObject* self, PyObject* args) {
    PyObject* cap = py_make_corr_guided_model(self, args);
    if (!cap) return nullptr;
    if (PyCapsule_SetDestructor(cap, pm3_corr_guided_destructor_v3) != 0) {
        Py_DECREF(cap);
        return nullptr;
    }
    return cap;
}

struct CoupledWorkspace {
    const CoupledEngine* eng_ptr = nullptr;
    FastBP bp_B_base;
    FastBP bp_B_fast;
    std::vector<std::int16_t> pr16;
    std::vector<int> b_to_a_starts;
    std::vector<int> b_to_a_acols;
    std::vector<float> l_prior_A_dyn_f32;
    std::vector<double> p_A_dyn;
    std::vector<double> qb_fast;
    std::vector<int> dirty_b_cols;
    std::vector<int> dirty_a_cols;
    std::vector<std::uint32_t> a_stamp;
    std::uint32_t stamp_cur = 1U;
    bool ready = false;

    void init(const CoupledEngine& eng) {
        eng_ptr = &eng;
        bp_B_base = eng.bp_B;
        bp_B_base.set_priors_precomputed(
            eng.priors_B_base.data(), eng.l_prior_B_base.data(), 1, eng.b_base_all_positive, eng.l_prior_B_base_f32.data()
        );
        bp_B_fast = eng.bp_B;
        bp_B_fast.set_priors_precomputed(
            eng.priors_B_base.data(), eng.l_prior_B_base.data(), 1, eng.b_base_all_positive, eng.l_prior_B_base_f32.data()
        );
        pr16.resize(static_cast<std::size_t>(eng.n_A));
        for (int j = 0; j < eng.n_A; ++j) {
            const double v = std::clamp(eng.l_prior_A_base[static_cast<std::size_t>(j)] * 256.0, -28000.0, 28000.0);
            pr16[static_cast<std::size_t>(j)] = static_cast<std::int16_t>(std::llround(v));
        }
        std::vector<std::vector<int>> tmp(static_cast<std::size_t>(eng.n_B));
        for (int ac : eng.coupled_cols_A) {
            const int s = eng.ca_starts[static_cast<std::size_t>(ac)];
            const int t = eng.ca_starts[static_cast<std::size_t>(ac + 1)];
            for (int k = s; k < t; ++k) {
                const int bc = eng.ca_bcol[static_cast<std::size_t>(k)];
                if (bc >= 0 && bc < eng.n_B) {
                    auto& vec = tmp[static_cast<std::size_t>(bc)];
                    if (vec.empty() || vec.back() != ac) vec.push_back(ac);
                }
            }
        }
        b_to_a_starts.assign(static_cast<std::size_t>(eng.n_B + 1), 0);
        std::size_t tot = 0;
        for (int bc = 0; bc < eng.n_B; ++bc) {
            auto& vec = tmp[static_cast<std::size_t>(bc)];
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            tot += vec.size();
            b_to_a_starts[static_cast<std::size_t>(bc + 1)] = static_cast<int>(tot);
        }
        b_to_a_acols.resize(tot);
        std::size_t pos = 0;
        for (int bc = 0; bc < eng.n_B; ++bc) {
            for (int ac : tmp[static_cast<std::size_t>(bc)]) {
                b_to_a_acols[pos++] = ac;
            }
        }
        l_prior_A_dyn_f32 = eng.l_prior_A_sb_zero_f32;
        p_A_dyn = eng.pa_given_sb_zero;
        qb_fast.assign(static_cast<std::size_t>(eng.n_B), 0.0);
        dirty_b_cols.reserve(256);
        dirty_a_cols.reserve(512);
        a_stamp.assign(static_cast<std::size_t>(eng.n_A), 0U);
        stamp_cur = 1U;
        ready = true;
    }

    std::uint32_t next_stamp() noexcept {
        if (++stamp_cur == 0U) {
            std::fill(a_stamp.begin(), a_stamp.end(), 0U);
            stamp_cur = 1U;
        }
        return stamp_cur;
    }
};

static std::mutex g_coupled_aux_mu;
static std::unordered_map<const CoupledEngine*, std::unique_ptr<CoupledWorkspace>> g_coupled_aux_map;

void erase_coupled_aux_v3(const CoupledEngine* eng) noexcept {
    if (!eng) return;
    std::lock_guard<std::mutex> lk(g_coupled_aux_mu);
    g_coupled_aux_map.erase(eng);
}

void pm3_coupled_destructor_v3(PyObject* capsule) {
    void* raw = PyCapsule_GetPointer(capsule, "corr_coupled_bp_engine");
    if (raw != nullptr) {
        erase_coupled_aux_v3(static_cast<const CoupledEngine*>(raw));
    } else {
        PyErr_Clear();
    }
    coupled_destructor(capsule);
}

PyObject* py_make_coupled_bp_engine_v3(PyObject* self, PyObject* args) {
    PyObject* cap = py_make_coupled_bp_engine(self, args);
    if (!cap) return nullptr;
    if (PyCapsule_SetDestructor(cap, pm3_coupled_destructor_v3) != 0) {
        Py_DECREF(cap);
        return nullptr;
    }
    return cap;
}

CoupledWorkspace& get_or_init_coupled_aux(const CoupledEngine& eng) {
    std::lock_guard<std::mutex> lk(g_coupled_aux_mu);
    auto& up = g_coupled_aux_map[&eng];
    if (!up || !up->ready || up->eng_ptr != &eng) {
        up = std::make_unique<CoupledWorkspace>();
        up->init(eng);
    }
    return *up;
}

// ============================================================================
// 2. Fast Math, Guide Builders, and Subset Prior Updater
// ============================================================================

inline double guided_exp_neg_pos(double x_pos) noexcept {
    if (x_pos >= 40.0) return 0.0;
    constexpr double inv_ln2 = 1.44269504088896340736;
    constexpr double ln2_hi = 0.69314718036912381649;
    constexpr double ln2_lo = 1.90821492927058770002e-10;
    const double nx = -x_pos;
    const double kf = std::nearbyint(nx * inv_ln2);
    const int k = static_cast<int>(kf);
    const double r = (nx - kf * ln2_hi) - kf * ln2_lo;
    const double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 + r * 0.008333333333333333))));
    const std::uint64_t pow2_bits = static_cast<std::uint64_t>(k + 1023) << 52;
    double scale = 1.0;
    std::memcpy(&scale, &pow2_bits, sizeof(scale));
    return p * scale;
}

inline double guided_sigmoid_neg(double l) noexcept {
    if (l >= 0.0) {
        const double z = guided_exp_neg_pos(l);
        return z / (1.0 + z);
    }
    const double z = guided_exp_neg_pos(-l);
    return 1.0 / (1.0 + z);
}

void build_bp_lookahead(
    FastBP& bp,
    int mode,
    double beta,
    double eps0,
    int thm1_clip_mode,
    double* out_q
) noexcept {
    if (mode == 1 || mode == 3) bp.compute_sum_abs();
    const double clip_hi = 1.0 - 1e-6;
    const double clip_lo = 1.0 - clip_hi;
    const double l_max_clip = (mode == 3) ? std::log(clip_hi / clip_lo) : 0.0;
    for (int j = 0; j < bp.n; ++j) {
        const double p = bp.prob[j];
        const double p_lo = (thm1_clip_mode > 0) ? std::min(p, 1.0 - p) : clip_lo;
        const double p_hi = (thm1_clip_mode >= 2) ? 0.5 : ((thm1_clip_mode == 1) ? std::max(p, 1.0 - p) : clip_hi);
        const double lp = bp.prior[j];
        const double lbp = bp.last_run_f32 ? static_cast<double>(bp.post_f32[j]) : bp.post[j];
        if (mode == 0) {
            const double lg = (1.0 - beta) * lp + beta * lbp;
            out_q[j] = std::min(p_hi, std::max(p_lo, guided_sigmoid_neg(lg)));
            continue;
        }
        if (mode == 4) {
            const double ext_c = std::min(8.0, std::max(-8.0, lbp - lp));
            const double lg = lp + beta * ext_c;
            out_q[j] = std::min(p_hi, std::max(p_lo, guided_sigmoid_neg(lg)));
            continue;
        }
        const double ext = lbp - lp;
        if (!(beta > 0.0) || !(ext < 0.0)) {
            out_q[j] = p;
            continue;
        }
        const double g_coh = std::min(1.0, std::abs(ext) / (bp.sum_abs[j] + 1e-12));
        const double lo_m = (thm1_clip_mode > 0) ? p_lo : std::min(clip_lo, p);
        if (mode == 1) {
            if (!(ext < -eps0)) { out_q[j] = p; continue; }
            const double lg = (1.0 - beta) * lp + beta * lbp;
            out_q[j] = std::min(p_hi, std::max(lo_m, guided_sigmoid_neg(lg)));
        } else {
            const double ce = g_coh * ext;
            if (!(ce < -eps0)) { out_q[j] = p; continue; }
            const double l_max = (thm1_clip_mode == 1) ? std::abs(lp) : l_max_clip;
            const double lg = (thm1_clip_mode >= 2) ? std::max(0.0, lp + beta * ce) : std::max(-l_max, lp + beta * ce);
            out_q[j] = std::min(p_hi, std::max(lo_m, guided_sigmoid_neg(lg)));
        }
    }
}

inline void update_coupled_priors(
    FastBP& bp,
    const double* base_p_ptr,
    const double* base_l_ptr,
    const double* dyn_p_ptr,
    const std::vector<int>& coupled_cols,
    int base_tag,
    const float* base_lf_ptr
) noexcept {
    if (bp.noncoupled_tag != base_tag) {
        std::memcpy(bp.prob.data(), base_p_ptr, static_cast<std::size_t>(bp.n) * sizeof(double));
        std::memcpy(bp.prior.data(), base_l_ptr, static_cast<std::size_t>(bp.n) * sizeof(double));
        bp.noncoupled_tag = base_tag;
    }
    if (bp.noncoupled_f32_tag != base_tag) {
        std::memcpy(bp.prior_f32.data(), base_lf_ptr, static_cast<std::size_t>(bp.n) * sizeof(float));
        bp.noncoupled_f32_tag = base_tag;
    }
    bp.prior_f32_valid = true;
    bp.prior_tag = 0;
    bool all_pos = true;
    double* prob = bp.prob.data();
    double* prior = bp.prior.data();
    float* prior_f32 = bp.prior_f32.data();
    for (int j : coupled_cols) {
        const double p = std::min(1.0 - 1e-12, std::max(1e-12, dyn_p_ptr[j]));
        prob[j] = p;
        const double lp = pm3::pm3_fast_log_pos((1.0 - p) / p);
        prior[j] = lp;
        prior_f32[j] = static_cast<float>(lp);
        if (__builtin_expect(lp <= 0.0, 0)) all_pos = false;
    }
    bp.prior_all_pos = all_pos;
}

// ============================================================================
// 3. Hybrid `puremass_v3_core.hpp` + Fallback Wrapper (`run_frontier_pm3_or_fallback`)
// ============================================================================

struct GuidedSweepResult {
    DecodeResult base;
    pm3::PM3WitnessOut witness;
};

template <bool TrackWitness>
GuidedSweepResult run_frontier_pm3_or_fallback(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    pm3::PM3HandleCache& cache,
    const double* phys_probs, std::size_t n_phys,
    const double* suffix_guide_probs, std::size_t n_sguide,
    const double* prefix_guide_probs, std::size_t n_pguide,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K, double Delta, double score_alpha,
    double gamma_lo, double gamma_hi, int l_lo, int l_hi
) {
    GuidedSweepResult out;
    pm3::update_corr_dense_decoupled_v3(
        handle, aux, cache,
        phys_probs, n_phys,
        suffix_guide_probs, n_sguide,
        prefix_guide_probs, n_pguide,
        gamma_lo
    );
    const NativeModel& model = *handle.model;
    if (model.active4_supported && !model.force_full_key &&
        !model.has_completion_constraints && model.n_limbs > kCompactLimbs) {
        out.base = pm3::dispatch_puremass_v3_impl<TrackWitness>(
            handle, aux,
            cache.col_q_pref, cache.col_q_eq_p.data(),
            syndrome, K, Delta, score_alpha,
            gamma_lo, gamma_hi, l_lo, l_hi,
            nullptr, nullptr, nullptr, nullptr,
            TrackWitness ? &out.witness : nullptr
        );
        return out;
    }

    ensure_all_patterns_fresh(handle, aux);
    out.base = decode_corr_dual_lazy(handle, aux, syndrome, K, Delta, score_alpha, 0, 0);
    if constexpr (TrackWitness) {
        if (out.base.ok) {
            ViterbiSupportResult vr = decode_viterbi_support_native(
                *handle.model, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
                syndrome, std::min(K, 1024), Delta, score_alpha, true
            );
            out.witness.coset_witnesses.reserve(vr.coset_reps.size());
            for (auto& kv : vr.coset_reps) {
                pm3::PM3CosetWitness cw;
                cw.logical = kv.first;
                cw.best_branch_lp = kv.second.first;
                cw.toggled_orig_cols = std::move(kv.second.second);
                std::sort(cw.toggled_orig_cols.begin(), cw.toggled_orig_cols.end());
                out.witness.coset_witnesses.push_back(std::move(cw));
            }
        }
    }
    return out;
}

// ============================================================================
// 4. 8-Lane Lockstep `float32` Relay-BP Rescue (`run_relay8_lockstep_f32`)
// ============================================================================

struct Relay8Scratch {
    std::vector<float> post8;
    std::vector<float> c8;
    std::vector<float> gam8;
    std::vector<float> v_row;
    std::vector<std::uint8_t> syn_mask_row;
};

static thread_local Relay8Scratch g_tls_relay8;

int run_relay8_lockstep_f32(
    FastBP& bp,
    const unsigned char* syn_ptr,
    int init_best_rw,
    int max_iters_per_leg,
    int cap_sols,
    std::uint64_t seed_base
) noexcept {
    bp.ensure_prior_f32();
    bp.relay_n_conv = 0;
    for (auto& v : bp.relay_sol_toggles) v.clear();
    int best_rw = init_best_rw;

    const int n = bp.n;
    const int m = bp.m;
    const int ne = static_cast<int>(bp.columns.size());
    if (m <= 0 || n <= 0) return 0;

    int max_row_len = 0;
    const int* starts = bp.starts.data();
    for (int r = 0; r < m; ++r) {
        const int len = starts[r + 1] - starts[r];
        if (len > max_row_len) max_row_len = len;
    }

    auto& sc = g_tls_relay8;
    if (static_cast<int>(sc.post8.size()) < n * 8) sc.post8.resize(static_cast<std::size_t>(n) * 8U);
    if (static_cast<int>(sc.c8.size()) < ne * 8) sc.c8.resize(static_cast<std::size_t>(ne) * 8U);
    if (static_cast<int>(sc.gam8.size()) < n * 8) sc.gam8.resize(static_cast<std::size_t>(n) * 8U);
    if (static_cast<int>(sc.v_row.size()) < max_row_len * 8) sc.v_row.resize(static_cast<std::size_t>(max_row_len) * 8U);
    if (static_cast<int>(sc.syn_mask_row.size()) < m) sc.syn_mask_row.resize(static_cast<std::size_t>(m));

    std::uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (seed_base * 0xBF58476D1CE4E5B9ULL);
    auto next_u01 = [&]() noexcept -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<float>(((rng * 2685821657736338717ULL) >> 40) * (1.0 / 16777216.0));
    };

    const float* base_post = bp.post_f32.data();
    const float* base_pr = bp.prior_f32.data();
    for (int j = 0; j < n; ++j) {
        const float bp_j = base_post[j];
        const float pr_j = base_pr[j];
        float* g_dst = sc.gam8.data() + static_cast<std::size_t>(j) * 8U;
        float* p_dst = sc.post8.data() + static_cast<std::size_t>(j) * 8U;
        for (int l = 0; l < 8; ++l) {
            const float center = (l < 4) ? 0.125f : 0.25f;
            const float width = (l < 4) ? 0.50f : 0.70f;
            const float g = center + width * (next_u01() - 0.5f);
            g_dst[l] = g;
            p_dst[l] = (1.0f - g) * pr_j + g * bp_j;
        }
    }
    std::memset(sc.c8.data(), 0, static_cast<std::size_t>(ne) * 8U * sizeof(float));

    constexpr float scale_f = 0.6875f;
    float* v_row = sc.v_row.data();
    const int* cols = bp.columns.data();
    float* post8 = sc.post8.data();
    float* c8 = sc.c8.data();
    const float* gam8 = sc.gam8.data();
    std::uint8_t* syn_mask_row = sc.syn_mask_row.data();
    std::uint8_t leg_done[8] = {0};

    for (int it = 1; it <= max_iters_per_leg; ++it) {
        for (int r = 0; r < m; ++r) {
            const int s = starts[r], t = starts[r + 1];
            const int len = t - s;
            if (len <= 0) continue;
            const std::uint32_t syn_bit = syn_ptr[r] ? 1U : 0U;

            alignas(32) float mn1[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
            alignas(32) float mn2[8] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
            alignas(32) int min_k[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            alignas(32) std::uint32_t sgn[8] = {syn_bit, syn_bit, syn_bit, syn_bit, syn_bit, syn_bit, syn_bit, syn_bit};

            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                const float* p_ptr = post8 + static_cast<std::size_t>(col) * 8U;
                const float* c_ptr = c8 + static_cast<std::size_t>(e) * 8U;
                float* vr_ptr = v_row + static_cast<std::size_t>(k) * 8U;
                for (int l = 0; l < 8; ++l) {
                    const float ve = p_ptr[l] - c_ptr[l];
                    vr_ptr[l] = ve;
                    sgn[l] ^= static_cast<std::uint32_t>(ve <= 0.0f);
                    const float av = std::abs(ve);
                    if (av < mn1[l]) { mn2[l] = mn1[l]; mn1[l] = av; min_k[l] = k; }
                    else if (av < mn2[l]) { mn2[l] = av; }
                }
            }
            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                float* p_ptr = post8 + static_cast<std::size_t>(col) * 8U;
                float* c_ptr = c8 + static_cast<std::size_t>(e) * 8U;
                const float* vr_ptr = v_row + static_cast<std::size_t>(k) * 8U;
                for (int l = 0; l < 8; ++l) {
                    const float ve = vr_ptr[l];
                    const float mag = (k == min_k[l]) ? mn2[l] : mn1[l];
                    const std::uint32_t esgn = sgn[l] ^ static_cast<std::uint32_t>(ve <= 0.0f);
                    const float nc = std::clamp(mag * (esgn ? -scale_f : scale_f), -32.0f, 32.0f);
                    c_ptr[l] = nc;
                    p_ptr[l] = ve + nc;
                }
            }
        }
        if ((it & 3) == 0) {
            for (int j = 0; j < n; ++j) {
                float* p_ptr = post8 + static_cast<std::size_t>(j) * 8U;
                const float* g_ptr = gam8 + static_cast<std::size_t>(j) * 8U;
                const float diff = base_post[j] - base_pr[j];
                for (int l = 0; l < 8; ++l) p_ptr[l] += 0.15f * g_ptr[l] * diff;
            }
        }
        for (int r = 0; r < m; ++r) syn_mask_row[r] = syn_ptr[r] ? 0xFFU : 0x00U;
        for (int j = 0; j < n; ++j) {
            const float* p_ptr = post8 + static_cast<std::size_t>(j) * 8U;
            std::uint8_t neg_m = 0U;
            for (int l = 0; l < 8; ++l) if (p_ptr[l] <= 0.0f) neg_m |= static_cast<std::uint8_t>(1U << l);
            if (neg_m != 0U) {
                for (int a = bp.cstarts[j]; a < bp.cstarts[j + 1]; ++a) syn_mask_row[bp.col_rows[a]] ^= neg_m;
            }
        }
        int rw8[8] = {0};
        for (int r = 0; r < m; ++r) {
            const std::uint8_t sm = syn_mask_row[r];
            if (sm != 0U) for (int l = 0; l < 8; ++l) rw8[l] += (sm >> l) & 1;
        }
        for (int l = 0; l < 8; ++l) {
            if (rw8[l] < best_rw) best_rw = rw8[l];
            if (rw8[l] == 0 && !leg_done[l]) {
                leg_done[l] = 1U;
                std::vector<int> cand;
                cand.reserve(24);
                for (int j = 0; j < n; ++j) {
                    if (post8[static_cast<std::size_t>(j) * 8U + static_cast<std::size_t>(l)] <= 0.0f) cand.push_back(j);
                }
                bool dup = false;
                for (int s = 0; s < bp.relay_n_conv; ++s) {
                    if (bp.relay_sol_toggles[static_cast<std::size_t>(s)] == cand) { dup = true; break; }
                }
                if (!dup && bp.relay_n_conv < 3) {
                    double ll = 0.0;
                    for (int j : cand) ll -= bp.prior[j];
                    bp.relay_sol_toggles[static_cast<std::size_t>(bp.relay_n_conv)] = std::move(cand);
                    bp.relay_sol_ll[static_cast<std::size_t>(bp.relay_n_conv)] = ll;
                    ++bp.relay_n_conv;
                }
            }
        }
        if (bp.relay_n_conv >= cap_sols) return 0;
    }
    return (bp.relay_n_conv > 0) ? 0 : best_rw;
}

// ============================================================================
// 5. Envelope & Inline PM3CosetWitness Joint `[D_A; D_B]` Reconciliation
// ============================================================================

struct CosetEnvelope {
    bool ok = false;
    LogicalMask logical_hat{};
    double log_evidence = -std::numeric_limits<double>::infinity();
    double gap = -std::numeric_limits<double>::infinity();
    std::map<LogicalMask, double> coset_max_lm;
};

CosetEnvelope compute_coset_envelope_pm3(const std::vector<const DecodeResult*>& passes) {
    CosetEnvelope out;
    const double neg_inf = -std::numeric_limits<double>::infinity();
    for (const DecodeResult* rp : passes) {
        if (!rp || !rp->ok) continue;
        for (const auto& kv : rp->terminal_log_masses) {
            if (!std::isfinite(kv.second)) continue;
            auto it = out.coset_max_lm.find(kv.first);
            if (it == out.coset_max_lm.end()) out.coset_max_lm[kv.first] = kv.second;
            else if (kv.second > it->second) it->second = kv.second;
        }
    }
    if (out.coset_max_lm.empty()) return out;

    out.ok = true;
    double top1 = neg_inf, top2 = neg_inf;
    bool have_hat = false;
    for (const auto& kv : out.coset_max_lm) {
        out.log_evidence = pm3::pm3_logaddexp(out.log_evidence, kv.second);
        if (!have_hat || kv.second > top1 || (kv.second == top1 && kv.first < out.logical_hat)) {
            top2 = top1; top1 = kv.second; out.logical_hat = kv.first; have_hat = true;
        } else if (kv.second > top2) {
            top2 = kv.second;
        }
    }
    out.gap = std::isfinite(top2) ? (top1 - top2) : std::numeric_limits<double>::infinity();
    return out;
}

inline bool logical_mask_eq_v3(const LogicalMask& a, const LogicalMask& b, int n_logical_limbs) noexcept {
    for (int i = 0; i < n_logical_limbs; ++i) {
        if (a[static_cast<std::size_t>(i)] != b[static_cast<std::size_t>(i)]) return false;
    }
    return true;
}

double score_coset_joint_b_pm3(
    CoupledEngine& eng,
    DualGuidedModel* hb0,
    DualGuidedModel* hb1,
    const unsigned char* sb_ptr,
    bool is_sb_zero,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome_b,
    const std::vector<int>& tog_A,
    int k_b_eval,
    double delta_b_eval,
    double alpha,
    int thm1_clip_mode,
    int l_lo,
    int l_hi,
    std::uint64_t& io_transitions,
    bool& out_valid,
    double gamma_joint_b = 0.0
) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    double ll_A = eng.base_ll_A_zero;
    for (int col : tog_A) {
        if (col >= 0 && col < eng.n_A) ll_A += eng.base_tog_lo_A[static_cast<std::size_t>(col)];
    }

    std::memset(eng.qa_scratch.data(), 0, static_cast<std::size_t>(eng.n_A) * sizeof(double));
    for (int col : tog_A) {
        if (col >= 0 && col < eng.n_A) eng.qa_scratch[static_cast<std::size_t>(col)] = 1.0;
    }
    eng.map_a_to_b(eng.qa_scratch.data(), eng.pb_cond_scratch.data());
    for (int col : tog_A) {
        if (col >= 0 && col < eng.n_A) eng.qa_scratch[static_cast<std::size_t>(col)] = 0.0;
    }

    if (is_sb_zero) {
        double ll_B0 = 0.0;
        for (int k = 0; k < eng.n_B; ++k) ll_B0 += std::log1p(-eng.pb_cond_scratch[static_cast<std::size_t>(k)]);
        out_valid = true;
        return ll_A + ll_B0;
    }

    if (hb0 != nullptr) {
        // Exact measure-preserving binary complementation on sector B whenever pb_cond > 0.5
        std::vector<double> pb_norm(static_cast<std::size_t>(eng.n_B));
        std::vector<unsigned char> sb_norm(sb_ptr, sb_ptr + eng.m_B);
        std::array<std::uint64_t, kMaxLimbs> syn_b_norm = syndrome_b;
        bool any_b_comp = false;
        for (int k = 0; k < eng.n_B; ++k) {
            const double pv = eng.pb_cond_scratch[static_cast<std::size_t>(k)];
            if (pv > 0.5) {
                any_b_comp = true;
                pb_norm[static_cast<std::size_t>(k)] = 1.0 - pv;
                const int cs = eng.bp_B.cstarts[static_cast<std::size_t>(k)];
                const int ce = eng.bp_B.cstarts[static_cast<std::size_t>(k + 1)];
                for (int e = cs; e < ce; ++e) {
                    const int r = eng.bp_B.col_rows[static_cast<std::size_t>(e)];
                    sb_norm[static_cast<std::size_t>(r)] ^= 1U;
                    syn_b_norm[static_cast<std::size_t>(r >> 6)] ^= (std::uint64_t{1} << (r & 63));
                }
            } else {
                pb_norm[static_cast<std::size_t>(k)] = pv;
            }
        }
        (void)any_b_comp;
        update_coupled_priors(
            eng.bp_B, eng.pb_given_sa_zero.data(), eng.l_prior_B_sa_zero.data(),
            pb_norm.data(), eng.coupled_cols_B, 2, eng.l_prior_B_sa_zero_f32.data()
        );
        int bg_it = 0;
        eng.bp_B.run_f32(sb_norm.data(), 1, 1, 12, 0.625f, true, bg_it, false, 0, nullptr, true);
        build_bp_lookahead(eng.bp_B, 3, 0.5, 0.25, thm1_clip_mode, eng.qb_guide_scratch.data());

        double best_log_zb = neg_inf;
        bool need_hb1 = true;
        {
            std::lock_guard<std::mutex> lk0(hb0->mutex);
            auto& aux_b0 = get_or_init_aux(*hb0);
            auto& cache_b0 = pm3::get_or_init_pm3_cache(*hb0, aux_b0);
            GuidedSweepResult rb0 = run_frontier_pm3_or_fallback<false>(
                *hb0, aux_b0, cache_b0,
                pb_norm.data(), static_cast<std::size_t>(eng.n_B),
                eng.qb_guide_scratch.data(), static_cast<std::size_t>(eng.n_B),
                eng.qb_guide_scratch.data(), static_cast<std::size_t>(eng.n_B),
                syn_b_norm, k_b_eval, delta_b_eval, alpha, gamma_joint_b, gamma_joint_b, l_lo, l_hi
            );
            io_transitions += rb0.base.stats.transition_evals;
            if (rb0.base.ok && std::isfinite(rb0.base.log_evidence)) {
                best_log_zb = rb0.base.log_evidence;
                if (rb0.base.terminal_log_masses.size() == 1 &&
                    rb0.base.stats.max_post_prune_state_count < static_cast<std::uint64_t>(k_b_eval)) {
                    need_hb1 = false;
                }
            }
        }
        if (need_hb1 && hb1 != nullptr) {
            std::lock_guard<std::mutex> lk1(hb1->mutex);
            auto& aux_b1 = get_or_init_aux(*hb1);
            auto& cache_b1 = pm3::get_or_init_pm3_cache(*hb1, aux_b1);
            GuidedSweepResult rb1 = run_frontier_pm3_or_fallback<false>(
                *hb1, aux_b1, cache_b1,
                pb_norm.data(), static_cast<std::size_t>(eng.n_B),
                eng.qb_guide_scratch.data(), static_cast<std::size_t>(eng.n_B),
                eng.qb_guide_scratch.data(), static_cast<std::size_t>(eng.n_B),
                syn_b_norm, k_b_eval, delta_b_eval, alpha, gamma_joint_b, gamma_joint_b, l_lo, l_hi
            );
            io_transitions += rb1.base.stats.transition_evals;
            if (rb1.base.ok && std::isfinite(rb1.base.log_evidence) && rb1.base.log_evidence > best_log_zb) {
                best_log_zb = rb1.base.log_evidence;
            }
        }
        if (std::isfinite(best_log_zb)) {
            out_valid = true;
            return ll_A + best_log_zb;
        }
    }

    bool v_fb = false;
    const double j_fb = eng.score_joint_chain_coset(sb_ptr, is_sb_zero, tog_A, 8, v_fb);
    out_valid = v_fb;
    return v_fb ? j_fb : neg_inf;
}

bool reconcile_joint_cosets_inline_pm3(
    CoupledEngine& eng,
    const std::vector<const GuidedSweepResult*>& witness_sources,
    DualGuidedModel* hb0,
    DualGuidedModel* hb1,
    const unsigned char* sb_ptr,
    bool is_sb_zero,
    int k_b_eval,
    double delta_b_eval,
    double alpha,
    int thm1_clip_mode,
    int l_lo,
    int l_hi,
    int max_cosets,
    const CosetEnvelope& env_cond,
    LogicalMask& io_logical,
    std::uint64_t& io_transitions,
    const std::vector<int>* comp_cols = nullptr,
    double gamma_joint_b = 0.0
) {
    std::map<LogicalMask, std::vector<std::vector<int>>> coset_witnesses;
    for (const GuidedSweepResult* src : witness_sources) {
        if (!src || !src->base.ok) continue;
        for (const pm3::PM3CosetWitness& cw : src->witness.coset_witnesses) {
            auto& vec = coset_witnesses[cw.logical];
            bool dup = false;
            for (const auto& ex : vec) {
                if (ex == cw.toggled_orig_cols) { dup = true; break; }
            }
            if (!dup && vec.size() < 4U) vec.push_back(cw.toggled_orig_cols);
        }
    }
    if (coset_witnesses.size() < 2U) return false;

    std::vector<std::pair<double, LogicalMask>> ranked;
    ranked.reserve(coset_witnesses.size());
    for (const auto& kv : coset_witnesses) {
        double pri_lm = -1e100;
        auto it = env_cond.coset_max_lm.find(kv.first);
        if (it != env_cond.coset_max_lm.end()) pri_lm = it->second;
        ranked.push_back({pri_lm, kv.first});
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (static_cast<int>(ranked.size()) > max_cosets) ranked.resize(static_cast<std::size_t>(max_cosets));

    std::array<std::uint64_t, kMaxLimbs> syndrome_b{};
    for (int r = 0; r < eng.m_B; ++r) {
        if (sb_ptr[r]) syndrome_b[static_cast<std::size_t>(r >> 6)] |= (std::uint64_t{1} << (r & 63));
    }

    const double neg_inf = -std::numeric_limits<double>::infinity();
    double best_joint = neg_inf;
    LogicalMask best_lm = io_logical;
    int valid_cnt = 0;

    for (const auto& rk : ranked) {
        const LogicalMask& lm = rk.second;
        double coset_j = neg_inf;
        bool coset_ok = false;
        for (const auto& tog_raw : coset_witnesses[lm]) {
            std::vector<int> tog_uncomp;
            const std::vector<int>* tog_ptr = &tog_raw;
            if (comp_cols != nullptr && !comp_cols->empty()) {
                tog_uncomp = tog_raw;
                std::sort(tog_uncomp.begin(), tog_uncomp.end());
                std::vector<int> symdiff;
                symdiff.reserve(tog_uncomp.size() + comp_cols->size());
                std::set_symmetric_difference(
                    tog_uncomp.begin(), tog_uncomp.end(),
                    comp_cols->begin(), comp_cols->end(),
                    std::back_inserter(symdiff)
                );
                tog_uncomp.swap(symdiff);
                tog_ptr = &tog_uncomp;
            }
            bool w_ok = false;
            const double j_ll = score_coset_joint_b_pm3(
                eng, hb0, hb1, sb_ptr, is_sb_zero, syndrome_b, *tog_ptr,
                k_b_eval, delta_b_eval, alpha, thm1_clip_mode, l_lo, l_hi, io_transitions, w_ok, gamma_joint_b
            );
            if (w_ok && std::isfinite(j_ll)) {
                coset_j = coset_ok ? pm3::pm3_logaddexp(coset_j, j_ll) : j_ll;
                coset_ok = true;
            }
        }
        if (coset_ok) {
            ++valid_cnt;
            if (valid_cnt == 1 || coset_j > best_joint || (coset_j == best_joint && lm < best_lm)) {
                best_joint = coset_j;
                best_lm = lm;
            }
        }
    }
    if (valid_cnt >= 2) {
        io_logical = best_lm;
        return true;
    }
    return false;
}

// ============================================================================
// 6. Single-shot coupled decoder (`decode_coupled_core`)
// ============================================================================

struct GuidedDecoderConfig {
    double l_ext_clip = 11.512925464970229;
    double s0_margin = 0.0;
    int s1_fast_k = 64;
    double s1_fast_delta = 14.0;
    int s1_k = 512;
    double s1_delta = 16.0;
    int s15_k = 4096;
    double s15_delta = 16.0;
    double tau_margin = 2.0;
    double tau_s2_margin = 0.25;
    double tau_evid_diff = 1.0;
    double tau_reconcile_gap = 4.0;
    int s2_k = 8192;
    double s2_delta = 24.0;
    double gamma_s2 = 0.0;
    int use_envelope = 1;
    int s2_guide_mode = 0;
    int b_rescue_mode = 1;
    int joint_reconcile_mode = 1;
    int s1_joint_reconcile = 1;
    int b_eval_k = 1024;
    int thm1_clip_mode = 2;
    int simd_relay_mode = 1;
    int one_way_mode = 1;
    double fast_1way_s0_margin = 2.0;   // >= 0: 100%-coupled strict b_rw==0 1-way NMS fast Stage-0; < 0: disabled
    double gamma_joint_b = 0.0;
    double score_alpha = 0.8;
    double gamma_s1 = 0.0;
    double gamma_hi_s2 = -1.0;
    int l_lo = 64;
    int l_hi = 4096;
};

struct SingleShotOutV3 {
    bool ok = false;
    LogicalMask logical{};
    int stage = 0;
    int b_conv = 0;
    int reconciled = 0;
    int hit_k_cap = 0;
    std::uint64_t transitions = 0;
    double wall_s = 0.0;
    double margin = 0.0;
};

void decode_coupled_core(
    CoupledEngine& eng,
    CoupledWorkspace& c_aux,
    DualGuidedModel* h0,
    DualGuidedModel* h1,
    DualGuidedModel* hb0,
    DualGuidedModel* hb1,
    const unsigned char* sa_ptr,
    const unsigned char* sb_ptr,
    const GuidedDecoderConfig& cfg,
    bool skip_s0_pre_bp,
    SingleShotOutV3& out
) {
    const double t0 = now_seconds();
    out = SingleShotOutV3{};
    const int n_logical_limbs = h0->model->n_logical_limbs;
    const double alpha = cfg.score_alpha;
    const double gamma_hi_s2 = (cfg.gamma_hi_s2 < 0.0) ? cfg.gamma_s2 : cfg.gamma_hi_s2;

    const bool target_only = (cfg.one_way_mode < 0) || (eng.m_B == 0) || (eng.n_B == 0);
    const bool sa_all_zero = sa_is_all_zero_bytes(sa_ptr, eng.m_A);
    const bool sb_all_zero = target_only || sa_is_all_zero_bytes(sb_ptr, eng.m_B);
    const bool fast_schedule = (cfg.s15_k == 0 && !cfg.use_envelope);
    const bool a_zero_is_modal = target_only ? eng.a_base_all_positive : eng.a_helper_zero_all_positive;
    for (int r : eng.empty_target_rows) {
        if (sa_ptr[r]) {
            out.wall_s = now_seconds() - t0;
            return;
        }
    }
    if (sa_all_zero && sb_all_zero && a_zero_is_modal) {
        out.ok = true;
        out.logical = LogicalMask{};
        out.stage = 0;
        out.b_conv = 1;
        out.margin = std::numeric_limits<double>::infinity();
        out.wall_s = now_seconds() - t0;
        return;
    }

    std::lock_guard<std::mutex> lock_eng(eng.mutex);
    eng.ensure_orig_logical(*h0->model);

    int sa_wt = 0;
    for (int r = 0; r < eng.m_A; ++r) sa_wt += (sa_ptr[r] != 0U) ? 1 : 0;
    int sb_wt = 0;
    if (!target_only) {
        for (int r = 0; r < eng.m_B; ++r) sb_wt += (sb_ptr[r] != 0U) ? 1 : 0;
    }

    const bool is_sb_zero_fast = target_only || (sb_wt == 0);
    if (!skip_s0_pre_bp && cfg.fast_1way_s0_margin >= 0.0) {
        // Fast f32 NMS Stage-0:
        // - target_only (one_way_mode < 0): uses true marginal priors_A_base (zero s_B conditioning).
        // - 1W mode (one_way_mode > 0): strictly one-way s_B -> p_A(s_B) (zero s_A -> B).
        bool b_fast_ok = true;
        bool b_unconv_flag = false;
        bool a_all_pos = a_zero_is_modal;
        const float* l_prior_a_ptr = target_only
            ? eng.l_prior_A_base_f32.data()
            : eng.l_prior_A_sb_zero_f32.data();
        c_aux.dirty_b_cols.clear();
        c_aux.dirty_a_cols.clear();

        if (!is_sb_zero_fast) {
            int b_it = 0;
            const int b_rw_fast = c_aux.bp_B_fast.run_f32(
                sb_ptr, /*sum_product=*/0, /*schedule=*/1,
                /*max_iters=*/8, /*scale=*/0.85f,
                /*early_stop=*/true, b_it, /*use_min_rw_snapshot=*/true,
                /*stall_limit=*/3, eng.l_prior_B_base_f32.data(),
                /*sync_double_post=*/false, eng.b_base_all_positive, 0.0f
            );
            const int max_b_soft_rw = (cfg.one_way_mode >= 2) ? 0 : 12;
            if (b_rw_fast <= max_b_soft_rw) {
                const bool b_conv = (b_rw_fast == 0);
                const double beta_b = b_conv ? 1.0 : 0.65;
                const float thresh_f = 10.5f;
                const std::uint32_t st = c_aux.next_stamp();
                for (int bc : eng.coupled_cols_B) {
                    const float pv_raw = c_aux.bp_B_fast.post_f32[bc];
                    const float pv_eff = b_conv
                        ? pv_raw
                        : (eng.l_prior_B_base_f32[bc] + static_cast<float>(beta_b) * (pv_raw - eng.l_prior_B_base_f32[bc]));
                    if (__builtin_expect(pv_eff < thresh_f, 0)) {
                        const double lt = std::max(-cfg.l_ext_clip, static_cast<double>(pv_eff));
                        c_aux.qb_fast[static_cast<std::size_t>(bc)] = guided_sigmoid_neg(lt);
                        c_aux.dirty_b_cols.push_back(bc);
                        const int bs = c_aux.b_to_a_starts[static_cast<std::size_t>(bc)];
                        const int bt = c_aux.b_to_a_starts[static_cast<std::size_t>(bc + 1)];
                        for (int p_idx = bs; p_idx < bt; ++p_idx) {
                            const int ac = c_aux.b_to_a_acols[static_cast<std::size_t>(p_idx)];
                            if (c_aux.a_stamp[static_cast<std::size_t>(ac)] != st) {
                                c_aux.a_stamp[static_cast<std::size_t>(ac)] = st;
                                c_aux.dirty_a_cols.push_back(ac);
                            }
                        }
                    }
                }
                if (!c_aux.dirty_a_cols.empty()) {
                    for (int ac : c_aux.dirty_a_cols) {
                        double odd = 0.0;
                        const int s = eng.ca_starts[static_cast<std::size_t>(ac)];
                        const int t = eng.ca_starts[static_cast<std::size_t>(ac + 1)];
                        for (int k = s; k < t; ++k) {
                            const int bc = eng.ca_bcol[static_cast<std::size_t>(k)];
                            double pm = eng.ca_p[static_cast<std::size_t>(k)];
                            if (bc >= 0) {
                                const double q = c_aux.qb_fast[static_cast<std::size_t>(bc)];
                                pm = q * eng.ca_eb1[static_cast<std::size_t>(k)]
                                   + (1.0 - q) * eng.ca_eb0[static_cast<std::size_t>(k)];
                            }
                            odd += (1.0 - 2.0 * odd) * pm;
                        }
                        c_aux.p_A_dyn[ac] = odd;
                        const double pa_v = std::min(1.0 - 1e-9, std::max(1e-12, odd));
                        const float lp_f = static_cast<float>(std::log((1.0 - pa_v) / pa_v));
                        c_aux.l_prior_A_dyn_f32[static_cast<std::size_t>(ac)] = lp_f;
                        if (__builtin_expect(lp_f <= 0.0f, 0)) a_all_pos = false;
                    }
                    l_prior_a_ptr = c_aux.l_prior_A_dyn_f32.data();
                }
                if (!b_conv) b_unconv_flag = true;
            } else {
                b_fast_ok = false;
            }
        }

        bool fast_acc = false;
        double fast_margin = 0.0;
        LogicalMask hat_fast{};
        if (b_fast_ok) {
            const double req_a_margin = b_unconv_flag ? std::max(cfg.fast_1way_s0_margin, fast_schedule ? 1.5 : 2.5) : cfg.fast_1way_s0_margin;
            int a_it = 0;
            const int a_rw_fast = eng.bp_A.run_f32(
                sa_ptr, /*sum_product=*/0, /*schedule=*/1,
                /*max_iters=*/12, /*scale=*/0.85f,
                /*early_stop=*/true, a_it, /*use_min_rw_snapshot=*/false,
                /*stall_limit=*/4, l_prior_a_ptr,
                /*sync_double_post=*/false, /*custom_all_pos=*/a_all_pos,
                static_cast<float>(req_a_margin)
            );
            if (a_rw_fast == 0) {
                float min_abs_pf = std::numeric_limits<float>::infinity();
                const double* physical_p = target_only ? eng.priors_A_base.data() : c_aux.p_A_dyn.data();
                for (int j = 0; j < eng.n_A; ++j) {
                    const float pv = eng.bp_A.post_f32[j];
                    if ((pv <= 0.0f && physical_p[j] == 0.0) || (pv > 0.0f && physical_p[j] == 1.0)) {
                        min_abs_pf = -1.0f;
                        break;
                    }
                    const float ap = std::abs(pv);
                    if (ap < min_abs_pf) min_abs_pf = ap;
                    if (pv <= 0.0f) {
                        const LogicalMask& m = eng.orig_logical_masks[static_cast<std::size_t>(j)];
                        for (int l = 0; l < n_logical_limbs; ++l) hat_fast[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                    }
                }
                if (static_cast<double>(min_abs_pf) >= req_a_margin) {
                    fast_acc = true;
                    fast_margin = static_cast<double>(min_abs_pf);
                }
            }
        }
        for (int bc : c_aux.dirty_b_cols) c_aux.qb_fast[static_cast<std::size_t>(bc)] = 0.0;
        for (int ac : c_aux.dirty_a_cols) {
            c_aux.p_A_dyn[ac] = eng.pa_given_sb_zero[ac];
            c_aux.l_prior_A_dyn_f32[static_cast<std::size_t>(ac)] =
                eng.l_prior_A_sb_zero_f32[static_cast<std::size_t>(ac)];
        }
        if (fast_acc) {
            out.ok = true;
            out.logical = hat_fast;
            out.stage = 0;
            out.b_conv = b_unconv_flag ? 0 : 1;
            out.margin = fast_margin;
            out.wall_s = now_seconds() - t0;
            return;
        }
    }

    const bool is_sb_zero = target_only || (sb_wt == 0);
    int b_rw = 0;
    int orig_b_rw = 0;
    const double* pa_use = target_only
        ? eng.priors_A_base.data()
        : (is_sb_zero ? eng.pa_given_sb_zero.data() : eng.pa_scratch.data());

    if (!target_only && !is_sb_zero && cfg.one_way_mode > 0) {
        // Strictly one-way s_B-only conditioning (ZERO access to sa_ptr!)
        std::memcpy(eng.pb_scratch.data(), eng.priors_B_base.data(), static_cast<std::size_t>(eng.n_B) * sizeof(double));
        int b_it = 0;
        b_rw = c_aux.bp_B_base.run_f32(sb_ptr, 1, 1, 20, 0.625f, true, b_it, !fast_schedule, 0, nullptr, false);
        orig_b_rw = b_rw;
        if (b_rw == 0 || fast_schedule) {
            for (int bc : eng.coupled_cols_B) {
                const double l_chk = static_cast<double>(c_aux.bp_B_base.post_f32[bc]) - c_aux.bp_B_base.prior[bc];
                const double l_tot = std::min(cfg.l_ext_clip, std::max(-cfg.l_ext_clip, eng.l_prior_B_base[bc] + l_chk));
                eng.qb_scratch[bc] = guided_sigmoid_neg(l_tot);
            }
        } else {
            for (int j = 0; j < eng.n_B; ++j) {
                eng.l_chk_b_scratch[j] = static_cast<double>(c_aux.bp_B_base.post_f32[j]) - c_aux.bp_B_base.prior[j];
            }
            const int rw_rel = (cfg.simd_relay_mode > 0)
                ? run_relay8_lockstep_f32(c_aux.bp_B_base, sb_ptr, b_rw, 24, 3, 0xB0B0ULL)
                : c_aux.bp_B_base.run_relay_rescue_f32(sb_ptr, b_rw, 8, 24, 3, 0xB0B0ULL);
            if (rw_rel == 0 && c_aux.bp_B_base.relay_n_conv > 0) {
                b_rw = 0;
                c_aux.bp_B_base.build_relay_soft_extrinsic(
                    eng.priors_B_base.data(), eng.l_prior_B_base.data(), eng.l_chk_b_scratch.data(),
                    cfg.l_ext_clip, eng.qb_scratch.data(), 0.90
                );
            } else {
                for (int bc : eng.coupled_cols_B) {
                    const double l_tot = std::min(cfg.l_ext_clip, std::max(-cfg.l_ext_clip, eng.l_prior_B_base[bc] + eng.l_chk_b_scratch[bc]));
                    eng.qb_scratch[bc] = guided_sigmoid_neg(l_tot);
                }
            }
        }
        eng.map_b_to_a(eng.qb_scratch.data(), eng.pa_scratch.data());
    } else if (!target_only && !is_sb_zero) {
        // Legacy 2-way ablation mode only (one_way_mode == 0)
        int a0_it = 0;
        const int a0_rw = eng.bp_A.run_f32(
            sa_ptr, 1, 1, 8, 0.625f, true, a0_it, true, 0,
            eng.l_prior_A_base_f32.data(), false, true
        );
        const double beta0 = (a0_rw == 0) ? 0.85 : 0.50;
        for (int ac : eng.coupled_cols_A) {
            const double lbp = static_cast<double>(eng.bp_A.post_f32[ac]);
            const double lp = eng.l_prior_A_base[ac];
            const double ext_c = std::min(8.0, std::max(-8.0, lbp - lp));
            const double raw_q = guided_sigmoid_neg(lp + beta0 * ext_c);
            const double p = eng.priors_A_base[ac];
            const double p_lo = std::min(p, 1.0 - p);
            const double p_hi = (cfg.thm1_clip_mode >= 2) ? 0.5 : std::max(p, 1.0 - p);
            eng.qa_scratch[ac] = std::min(p_hi, std::max(p_lo, raw_q));
        }
        eng.map_a_to_b(eng.qa_scratch.data(), eng.pb_scratch.data());
        update_coupled_priors(
            eng.bp_B, eng.pb_given_sa_zero.data(), eng.l_prior_B_sa_zero.data(),
            eng.pb_scratch.data(), eng.coupled_cols_B, 2, eng.l_prior_B_sa_zero_f32.data()
        );
        int b_it = 0;
        b_rw = eng.bp_B.run_f32(sb_ptr, 1, 1, 20, 0.625f, true, b_it, true, 0, nullptr, false);
        if (b_rw == 0) {
            for (int bc : eng.coupled_cols_B) {
                const double l_chk = static_cast<double>(eng.bp_B.post_f32[bc]) - eng.bp_B.prior[bc];
                const double l_tot = std::min(cfg.l_ext_clip, std::max(-cfg.l_ext_clip, eng.l_prior_B_base[bc] + l_chk));
                eng.qb_scratch[bc] = guided_sigmoid_neg(l_tot);
            }
        } else {
            for (int j = 0; j < eng.n_B; ++j) eng.l_chk_b_scratch[j] = static_cast<double>(eng.bp_B.post_f32[j]) - eng.bp_B.prior[j];
            int b_it1 = 0;
            const int rw1 = c_aux.bp_B_base.run_f32(sb_ptr, 1, 1, 20, 0.625f, true, b_it1, true, 0, nullptr, false);
            bool used_base_b = false;
            if (rw1 < b_rw) {
                b_rw = rw1;
                used_base_b = true;
                std::memcpy(eng.pb_scratch.data(), eng.priors_B_base.data(), static_cast<std::size_t>(eng.n_B) * sizeof(double));
                for (int j = 0; j < eng.n_B; ++j) eng.l_chk_b_scratch[j] = static_cast<double>(c_aux.bp_B_base.post_f32[j]) - c_aux.bp_B_base.prior[j];
            }
            orig_b_rw = b_rw;
            if (b_rw > 0) {
                FastBP& rel_bp = (a0_rw > 0 && !used_base_b) ? c_aux.bp_B_base : eng.bp_B;
                if (&rel_bp == &c_aux.bp_B_base && !used_base_b) {
                    int dummy = 0;
                    c_aux.bp_B_base.run_f32(sb_ptr, 0, 1, 4, 0.625f, true, dummy, false, 0, nullptr, false);
                }
                const int rw_rel = (cfg.simd_relay_mode > 0)
                    ? run_relay8_lockstep_f32(rel_bp, sb_ptr, b_rw, 24, 3, 0xB0B0ULL)
                    : rel_bp.run_relay_rescue_f32(sb_ptr, b_rw, 8, 24, 3, 0xB0B0ULL);
                if (rw_rel == 0 && rel_bp.relay_n_conv > 0) {
                    b_rw = 0;
                    rel_bp.build_relay_soft_extrinsic(eng.priors_B_base.data(), eng.l_prior_B_base.data(), eng.l_chk_b_scratch.data(), cfg.l_ext_clip, eng.qb_scratch.data(), 0.90);
                } else {
                    for (int bc : eng.coupled_cols_B) eng.qb_scratch[bc] = guided_sigmoid_neg(std::min(cfg.l_ext_clip, std::max(-cfg.l_ext_clip, eng.l_prior_B_base[bc] + eng.l_chk_b_scratch[bc])));
                }
            } else {
                for (int bc : eng.coupled_cols_B) eng.qb_scratch[bc] = guided_sigmoid_neg(std::min(cfg.l_ext_clip, std::max(-cfg.l_ext_clip, eng.l_prior_B_base[bc] + eng.l_chk_b_scratch[bc])));
            }
        }
        eng.map_b_to_a(eng.qb_scratch.data(), eng.pa_scratch.data());
    }

    out.b_conv = (b_rw == 0) ? 1 : 0;

    static const std::vector<int> kEmptyCols;
    if (!a_zero_is_modal) {
        eng.bp_A.set_priors(pa_use);
    } else if (target_only) {
        update_coupled_priors(
            eng.bp_A, eng.priors_A_base.data(), eng.l_prior_A_base.data(),
            eng.priors_A_base.data(), kEmptyCols, 1, eng.l_prior_A_base_f32.data()
        );
    } else if (is_sb_zero) {
        update_coupled_priors(
            eng.bp_A, eng.pa_given_sb_zero.data(), eng.l_prior_A_sb_zero.data(),
            eng.pa_given_sb_zero.data(), eng.coupled_cols_A, 2, eng.l_prior_A_sb_zero_f32.data()
        );
    } else {
        update_coupled_priors(
            eng.bp_A, eng.pa_given_sb_zero.data(), eng.l_prior_A_sb_zero.data(),
            pa_use, eng.coupled_cols_A, 2, eng.l_prior_A_sb_zero_f32.data()
        );
    }

    if (cfg.s0_margin >= 0.0 && (fast_schedule || b_rw <= 6)) {
        int s0_it = 0;
        const int rw_s0 = eng.bp_A.run_f32(
            sa_ptr, 1, 1, 12, 0.625f, true, s0_it, false, 4,
            nullptr, false, false, static_cast<float>(cfg.s0_margin)
        );
        if (rw_s0 == 0) {
            float min_abs_p = std::numeric_limits<float>::infinity();
            LogicalMask hat_bp{};
            for (int j = 0; j < eng.n_A; ++j) {
                const float pv = eng.bp_A.post_f32[j];
                if ((pv <= 0.0f && pa_use[j] == 0.0) || (pv > 0.0f && pa_use[j] == 1.0)) {
                    min_abs_p = -1.0f;
                    break;
                }
                const float ap = std::abs(pv);
                if (ap < min_abs_p) min_abs_p = ap;
                if (pv <= 0.0f) {
                    const LogicalMask& m = eng.orig_logical_masks[static_cast<std::size_t>(j)];
                    for (int l = 0; l < n_logical_limbs; ++l) hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                }
            }
            const double req_m = fast_schedule ? cfg.s0_margin : (b_rw > 0) ? std::max(cfg.s0_margin, 1.50) : ((orig_b_rw == 0) ? cfg.s0_margin : std::max(cfg.s0_margin, 0.50));
            if (static_cast<double>(min_abs_p) >= req_m) {
                out.ok = true;
                out.logical = hat_bp;
                out.stage = 0;
                out.margin = static_cast<double>(min_abs_p);
                out.wall_s = now_seconds() - t0;
                return;
            }
        }
    }

    std::vector<double> pa_norm_vec(static_cast<std::size_t>(eng.n_A));
    std::vector<unsigned char> sa_norm_vec(static_cast<std::size_t>(eng.m_A));
    std::vector<int> comp_cols;
    LogicalMask ell_comp{};
    std::array<std::uint64_t, kMaxLimbs> syndrome{};
    auto build_complemented_view = [&](const double* pa_in) {
        comp_cols.clear();
        ell_comp = LogicalMask{};
        std::memcpy(sa_norm_vec.data(), sa_ptr, static_cast<std::size_t>(eng.m_A));
        for (int j = 0; j < eng.n_A; ++j) {
            const double pv = pa_in[j];
            if (pv > 0.5) {
                pa_norm_vec[static_cast<std::size_t>(j)] = 1.0 - pv;
                comp_cols.push_back(j);
                const int cs = eng.bp_A.cstarts[static_cast<std::size_t>(j)];
                const int ce = eng.bp_A.cstarts[static_cast<std::size_t>(j + 1)];
                for (int e = cs; e < ce; ++e) {
                    sa_norm_vec[static_cast<std::size_t>(eng.bp_A.col_rows[static_cast<std::size_t>(e)])] ^= 1U;
                }
                const LogicalMask& m = eng.orig_logical_masks[static_cast<std::size_t>(j)];
                for (int l = 0; l < n_logical_limbs; ++l) ell_comp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
            } else {
                pa_norm_vec[static_cast<std::size_t>(j)] = pv;
            }
        }
        syndrome.fill(0ULL);
        for (int r = 0; r < eng.m_A; ++r) {
            if (sa_norm_vec[static_cast<std::size_t>(r)]) syndrome[static_cast<std::size_t>(r >> 6)] |= (std::uint64_t{1} << (r & 63));
        }
        if (!comp_cols.empty()) {
            if (!a_zero_is_modal) {
                eng.bp_A.set_priors(pa_norm_vec.data());
            } else if (target_only) {
                update_coupled_priors(
                    eng.bp_A, eng.priors_A_base.data(), eng.l_prior_A_base.data(),
                    pa_norm_vec.data(), comp_cols, 1, eng.l_prior_A_base_f32.data()
                );
                eng.bp_A.noncoupled_tag = 0;
                eng.bp_A.noncoupled_f32_tag = 0;
            } else {
                update_coupled_priors(
                    eng.bp_A, eng.pa_given_sb_zero.data(), eng.l_prior_A_sb_zero.data(),
                    pa_norm_vec.data(), eng.coupled_cols_A, 2, eng.l_prior_A_sb_zero_f32.data()
                );
            }
        }
        pa_use = pa_norm_vec.data();
    };
    auto apply_ell_comp = [&](LogicalMask lm) noexcept -> LogicalMask {
        for (int l = 0; l < n_logical_limbs; ++l) lm[static_cast<std::size_t>(l)] ^= ell_comp[static_cast<std::size_t>(l)];
        return lm;
    };
    build_complemented_view(pa_use);
    FastHandleAux& aux0 = get_or_init_aux(*h0);
    FastHandleAux& aux1 = get_or_init_aux(*h1);

    int s1_it = 0;
    eng.bp_A.run_f32(sa_norm_vec.data(), 0, 0, 20, 0.625f, true, s1_it, false, 0, nullptr, false);
    build_bp_lookahead(eng.bp_A, fast_schedule ? 0 : 3, 0.5, 0.25, cfg.thm1_clip_mode, eng.qa_guide_scratch.data());

    auto hit_post_k_cap = [](const DecodeResult& r, int k_cap_limit) noexcept -> bool {
        return (k_cap_limit > 0) &&
            (r.stats.max_post_prune_state_count >= static_cast<std::uint64_t>(k_cap_limit));
    };

    // Strict post-K cap rejection is used when Stage 1.5 (s15_k > 0, deep preset) is active;
    // in fast mode (s15_k == 0), forward/backward singleton consensus accepts Stage 1a/1b
    // directly (matching Paper 1A Frontier-Fast) and escalates to Stage 2 on ambiguity/disagreement.
    const bool strict_cap_gate = (cfg.s15_k > 0);

    auto check_clean_gate = [&](const DecodeResult& a, const DecodeResult& b, int k_cap_limit, LogicalMask& accepted_hat) noexcept -> bool {
        if (!a.ok || !b.ok) return false;
        if (!std::isfinite(a.log_evidence) || !std::isfinite(b.log_evidence)) return false;
        if (!logical_mask_eq_v3(a.logical_hat, b.logical_hat, n_logical_limbs)) return false;
        const bool both_singleton = (a.terminal_log_masses.size() == 1) && (b.terminal_log_masses.size() == 1);
        const bool singleton_any = (a.terminal_log_masses.size() <= 1) || (b.terminal_log_masses.size() <= 1);
        if (strict_cap_gate && singleton_any && (hit_post_k_cap(a, k_cap_limit) || hit_post_k_cap(b, k_cap_limit))) return false;
        if (both_singleton) {
            accepted_hat = a.logical_hat;
            return true;
        }
        if (fast_schedule) return false;
        if (std::abs(a.log_evidence - b.log_evidence) > cfg.tau_evid_diff) return false;
        const double g0 = std::isnan(a.terminal_top_log_mass_gap) ? -1e300 : a.terminal_top_log_mass_gap;
        const double g1 = std::isnan(b.terminal_top_log_mass_gap) ? -1e300 : b.terminal_top_log_mass_gap;
        if (std::min(g0, g1) < cfg.tau_margin) return false;
        accepted_hat = a.logical_hat;
        return true;
    };

    const bool want_inline_witness = (!target_only && cfg.joint_reconcile_mode > 0 && !is_sb_zero && hb0 != nullptr);
    const std::size_t nA_sz = static_cast<std::size_t>(eng.n_A);
    auto pair_gap = [](const DecodeResult& a, const DecodeResult& b) noexcept -> double {
        const double g0 = std::isnan(a.terminal_top_log_mass_gap) ? std::numeric_limits<double>::infinity() : a.terminal_top_log_mass_gap;
        const double g1 = std::isnan(b.terminal_top_log_mass_gap) ? std::numeric_limits<double>::infinity() : b.terminal_top_log_mass_gap;
        return std::min(g0, g1);
    };

    // Stage 1a: Fast narrow probe (`TrackWitness = false` for zero DAG overhead!)
    if (cfg.s1_fast_k > 0 && cfg.s1_fast_k < cfg.s1_k && b_rw == 0 && (!strict_cap_gate || sa_wt <= 24)) {
        GuidedSweepResult rf0, rf1;
        {
            std::lock_guard<std::mutex> lk0(h0->mutex);
            auto& cache0 = pm3::get_or_init_pm3_cache(*h0, aux0);
            rf0 = run_frontier_pm3_or_fallback<false>(
                *h0, aux0, cache0, pa_use, nA_sz,
                eng.qa_guide_scratch.data(), nA_sz,
                eng.qa_guide_scratch.data(), nA_sz,
                syndrome, cfg.s1_fast_k, cfg.s1_fast_delta, alpha,
                cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi
            );
        }
        out.transitions += rf0.base.stats.transition_evals;
        const bool rf0_can_pass = rf0.base.ok &&
            (fast_schedule ? rf0.base.terminal_log_masses.size() == 1 : rf0.base.terminal_top_log_mass_gap >= cfg.tau_margin) &&
            !(strict_cap_gate && rf0.base.terminal_log_masses.size() <= 1 && hit_post_k_cap(rf0.base, cfg.s1_fast_k));
        if (rf0_can_pass) {
            {
                std::lock_guard<std::mutex> lk1(h1->mutex);
                auto& cache1 = pm3::get_or_init_pm3_cache(*h1, aux1);
                rf1 = run_frontier_pm3_or_fallback<false>(
                    *h1, aux1, cache1, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s1_fast_k, cfg.s1_fast_delta, alpha,
                    cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi
                );
            }
            out.transitions += rf1.base.stats.transition_evals;
            LogicalMask hat_acc{};
            if (check_clean_gate(rf0.base, rf1.base, cfg.s1_fast_k, hat_acc)) {
                out.ok = true;
                out.logical = apply_ell_comp(hat_acc);
                out.stage = 1;
                out.margin = pair_gap(rf0.base, rf1.base);
                out.wall_s = now_seconds() - t0;
                return;
            }
        }
    }

    // Stage 1b: Standard K=512, Delta=16 WITH inline PM3CosetWitness tracking!
    GuidedSweepResult r10, r11;
    bool have_r1 = false;
    if (cfg.s1_k > 0 && (fast_schedule || b_rw <= 8)) {
        {
            std::lock_guard<std::mutex> lk0(h0->mutex);
            auto& cache0 = pm3::get_or_init_pm3_cache(*h0, aux0);
            r10 = want_inline_witness
                ? run_frontier_pm3_or_fallback<true>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s1_k, cfg.s1_delta, alpha,
                    cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi)
                : run_frontier_pm3_or_fallback<false>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s1_k, cfg.s1_delta, alpha,
                    cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi);
        }
        out.transitions += r10.base.stats.transition_evals;
        const bool r10_not_capped = (!strict_cap_gate) || !hit_post_k_cap(r10.base, cfg.s1_k);
        const bool r10_worth_r11 = (cfg.s2_k <= 0 && cfg.s15_k <= 0) ||
            (r10.base.ok && r10_not_capped && (r10.base.terminal_top_log_mass_gap >= cfg.tau_s2_margin || cfg.s1_joint_reconcile > 0));
        if (fast_schedule ? (r10.base.ok && r10.base.terminal_log_masses.size() == 1) : r10_worth_r11) {
            {
                std::lock_guard<std::mutex> lk1(h1->mutex);
                auto& cache1 = pm3::get_or_init_pm3_cache(*h1, aux1);
                r11 = want_inline_witness
                    ? run_frontier_pm3_or_fallback<true>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        syndrome, cfg.s1_k, cfg.s1_delta, alpha,
                        cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi)
                    : run_frontier_pm3_or_fallback<false>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        syndrome, cfg.s1_k, cfg.s1_delta, alpha,
                        cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi);
            }
            out.transitions += r11.base.stats.transition_evals;
            have_r1 = true;

            LogicalMask hat_acc{};
            if (cfg.s2_k <= 0 && cfg.s15_k <= 0) {
                CosetEnvelope e1 = compute_coset_envelope_pm3({&r10.base, &r11.base});
                out.ok = e1.ok;
                out.logical = apply_ell_comp(e1.logical_hat);
                out.stage = 1;
                out.margin = e1.ok ? e1.gap : 0.0;
                out.wall_s = now_seconds() - t0;
                return;
            }
            if (check_clean_gate(r10.base, r11.base, cfg.s1_k, hat_acc)) {
                out.ok = true;
                out.logical = apply_ell_comp(hat_acc);
                out.stage = 1;
                out.margin = pair_gap(r10.base, r11.base);
                out.wall_s = now_seconds() - t0;
                return;
            }
            if (cfg.s1_joint_reconcile > 0 && r10.base.ok && r11.base.ok &&
                !hit_post_k_cap(r10.base, cfg.s1_k) && !hit_post_k_cap(r11.base, cfg.s1_k) &&
                std::isfinite(r10.base.log_evidence) && std::isfinite(r11.base.log_evidence) &&
                std::abs(r10.base.log_evidence - r11.base.log_evidence) <= cfg.tau_evid_diff) {
                CosetEnvelope e1 = compute_coset_envelope_pm3({&r10.base, &r11.base});
                const bool agree_1 = logical_mask_eq_v3(r10.base.logical_hat, r11.base.logical_hat, n_logical_limbs);
                if (e1.ok && agree_1 && e1.gap >= cfg.tau_s2_margin) {
                    LogicalMask cand_lm = e1.logical_hat;
                    if (want_inline_witness && e1.coset_max_lm.size() >= 2U && e1.gap < cfg.tau_reconcile_gap) {
                        if (reconcile_joint_cosets_inline_pm3(
                                eng, {&r10, &r11}, hb0, hb1, sb_ptr, is_sb_zero,
                                std::min(512, cfg.b_eval_k), 18.0, alpha, cfg.thm1_clip_mode,
                                cfg.l_lo, cfg.l_hi, 4, e1, cand_lm, out.transitions, &comp_cols, cfg.gamma_joint_b)) {
                            out.reconciled = 1;
                        }
                    }
                    out.ok = true;
                    out.logical = apply_ell_comp(cand_lm);
                    out.stage = 1;
                    out.margin = e1.gap;
                    out.wall_s = now_seconds() - t0;
                    return;
                }
            }
        }
    }

    // Stage 1.5: Width expansion `(K = s15_k, Delta = s15_delta = 16.0)` BEFORE opening Delta = 24 (`b_rw == 0`)!
    GuidedSweepResult r15_0, r15_1;
    bool have_r15 = false;
    if (cfg.s15_k > cfg.s1_k && b_rw == 0) {
        {
            std::lock_guard<std::mutex> lk0(h0->mutex);
            auto& cache0 = pm3::get_or_init_pm3_cache(*h0, aux0);
            r15_0 = want_inline_witness
                ? run_frontier_pm3_or_fallback<true>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s15_k, cfg.s15_delta, alpha,
                    cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi)
                : run_frontier_pm3_or_fallback<false>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s15_k, cfg.s15_delta, alpha,
                    cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi);
        }
        out.transitions += r15_0.base.stats.transition_evals;
        if (r15_0.base.ok && !hit_post_k_cap(r15_0.base, cfg.s15_k)) {
            {
                std::lock_guard<std::mutex> lk1(h1->mutex);
                auto& cache1 = pm3::get_or_init_pm3_cache(*h1, aux1);
                r15_1 = want_inline_witness
                    ? run_frontier_pm3_or_fallback<true>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        syndrome, cfg.s15_k, cfg.s15_delta, alpha,
                        cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi)
                    : run_frontier_pm3_or_fallback<false>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        eng.qa_guide_scratch.data(), nA_sz,
                        syndrome, cfg.s15_k, cfg.s15_delta, alpha,
                        cfg.gamma_s1, cfg.gamma_s1, cfg.l_lo, cfg.l_hi);
            }
            out.transitions += r15_1.base.stats.transition_evals;
            have_r15 = true;

            LogicalMask hat_15{};
            if (check_clean_gate(r15_0.base, r15_1.base, cfg.s15_k, hat_15)) {
                out.ok = true;
                out.logical = apply_ell_comp(hat_15);
                out.stage = 1;
                out.margin = pair_gap(r15_0.base, r15_1.base);
                out.wall_s = now_seconds() - t0;
                return;
            }
            if (r15_1.base.ok && !hit_post_k_cap(r15_1.base, cfg.s15_k) &&
                std::isfinite(r15_0.base.log_evidence) && std::isfinite(r15_1.base.log_evidence) &&
                std::abs(r15_0.base.log_evidence - r15_1.base.log_evidence) <= cfg.tau_evid_diff) {
                std::vector<const DecodeResult*> p15 = {&r15_0.base, &r15_1.base};
                if (have_r1) { p15.push_back(&r10.base); p15.push_back(&r11.base); }
                CosetEnvelope e15 = compute_coset_envelope_pm3(p15);
                const bool agree_15 = logical_mask_eq_v3(r15_0.base.logical_hat, r15_1.base.logical_hat, n_logical_limbs);
                if (e15.ok && (agree_15 || e15.gap >= cfg.tau_margin)) {
                    LogicalMask cand_lm = e15.logical_hat;
                    if (want_inline_witness && e15.coset_max_lm.size() >= 2U && (!agree_15 || e15.gap < cfg.tau_reconcile_gap)) {
                        std::vector<const GuidedSweepResult*> ws15 = {&r15_0, &r15_1};
                        if (have_r1) { ws15.push_back(&r10); ws15.push_back(&r11); }
                        if (reconcile_joint_cosets_inline_pm3(
                                eng, ws15, hb0, hb1, sb_ptr, is_sb_zero,
                                std::min(512, cfg.b_eval_k), 18.0, alpha, cfg.thm1_clip_mode,
                                cfg.l_lo, cfg.l_hi, 4, e15, cand_lm, out.transitions, &comp_cols, cfg.gamma_joint_b)) {
                            out.reconciled = 1;
                        }
                    }
                    out.ok = true;
                    out.logical = apply_ell_comp(cand_lm);
                    out.stage = 1;
                    out.margin = e15.gap;
                    out.wall_s = now_seconds() - t0;
                    return;
                }
            }
        }
    }

    // Stage 2: Deep escalation (`s2_k = 8192, s2_delta = 24.0`) + guarded `B`-rescue upgrade
    if (cfg.s2_k > 0) {
        bool pa_changed_s2 = false;
        if (!target_only && b_rw > 0 && !is_sb_zero && cfg.b_rescue_mode > 0) {
            if (cfg.one_way_mode <= 0) {
                b_rw = eng.refine_pa_with_feedback(
                    sa_ptr, sb_ptr, is_sb_zero, 20, cfg.l_ext_clip, 0,
                    true, (1 | 32), 8, eng.pa_scratch.data(), b_rw
                );
            }
            pa_changed_s2 = true;
            out.b_conv = (b_rw == 0) ? 1 : 0;
            pa_use = eng.pa_scratch.data();

            if (b_rw > 0 && hb0 != nullptr) {
                std::array<std::uint64_t, kMaxLimbs> syndrome_b{};
                for (int r = 0; r < eng.m_B; ++r) {
                    if (sb_ptr[r]) syndrome_b[static_cast<std::size_t>(r >> 6)] |= (std::uint64_t{1} << (r & 63));
                }
                if (cfg.one_way_mode > 0) {
                    std::memcpy(eng.pb_scratch.data(), eng.priors_B_base.data(), static_cast<std::size_t>(eng.n_B) * sizeof(double));
                    update_coupled_priors(
                        eng.bp_B, eng.priors_B_base.data(), eng.l_prior_B_base.data(),
                        eng.priors_B_base.data(), eng.coupled_cols_B, 3, eng.l_prior_B_base_f32.data()
                    );
                } else {
                    update_coupled_priors(
                        eng.bp_B, eng.pb_given_sa_zero.data(), eng.l_prior_B_sa_zero.data(),
                        eng.pb_scratch.data(), eng.coupled_cols_B, 2, eng.l_prior_B_sa_zero_f32.data()
                    );
                }
                int bg_it = 0;
                eng.bp_B.run_f32(sb_ptr, 1, 1, 10, 0.625f, true, bg_it, false, 0, nullptr, true);
                build_bp_lookahead(eng.bp_B, 3, 0.5, 0.25, cfg.thm1_clip_mode, eng.qb_guide_scratch.data());

                GuidedSweepResult bf, bb;
                const std::size_t nB_sz = static_cast<std::size_t>(eng.n_B);
                {
                    std::lock_guard<std::mutex> lk0(hb0->mutex);
                    auto& aux_b0 = get_or_init_aux(*hb0);
                    auto& cache_b0 = pm3::get_or_init_pm3_cache(*hb0, aux_b0);
                    bf = run_frontier_pm3_or_fallback<true>(
                        *hb0, aux_b0, cache_b0,
                        eng.pb_scratch.data(), nB_sz,
                        eng.qb_guide_scratch.data(), nB_sz,
                        eng.qb_guide_scratch.data(), nB_sz,
                        syndrome_b, 1024, 20.0, alpha, 0.0, 0.0, cfg.l_lo, cfg.l_hi
                    );
                }
                out.transitions += bf.base.stats.transition_evals;
                if (hb1 != nullptr) {
                    std::lock_guard<std::mutex> lk1(hb1->mutex);
                    auto& aux_b1 = get_or_init_aux(*hb1);
                    auto& cache_b1 = pm3::get_or_init_pm3_cache(*hb1, aux_b1);
                    bb = run_frontier_pm3_or_fallback<true>(
                        *hb1, aux_b1, cache_b1,
                        eng.pb_scratch.data(), nB_sz,
                        eng.qb_guide_scratch.data(), nB_sz,
                        eng.qb_guide_scratch.data(), nB_sz,
                        syndrome_b, 1024, 20.0, alpha, 0.0, 0.0, cfg.l_lo, cfg.l_hi
                    );
                    out.transitions += bb.base.stats.transition_evals;
                }
                auto pick_b_witness = [&](const DualGuidedModel* hm, const GuidedSweepResult& br) -> const std::vector<int>* {
                    if (br.witness.coset_witnesses.empty()) return nullptr;
                    if (br.base.ok && hm != nullptr) {
                        const int nb_log = hm->model->n_logical_limbs;
                        for (const auto& cw : br.witness.coset_witnesses) {
                            if (logical_mask_eq_v3(cw.logical, br.base.logical_hat, nb_log)) {
                                return &cw.toggled_orig_cols;
                            }
                        }
                    }
                    const auto* best = &br.witness.coset_witnesses[0];
                    for (std::size_t wi = 1; wi < br.witness.coset_witnesses.size(); ++wi) {
                        if (br.witness.coset_witnesses[wi].best_branch_lp > best->best_branch_lp) {
                            best = &br.witness.coset_witnesses[wi];
                        }
                    }
                    return &best->toggled_orig_cols;
                };
                const std::vector<int>* wf = pick_b_witness(hb0, bf);
                const std::vector<int>* wb = pick_b_witness(hb1, bb);
                if (wf || wb) {
                    for (int j = 0; j < eng.n_B; ++j) eng.qb_vit_scratch[j] = eng.priors_B_base[j];
                    if (wf && wb) {
                        for (int c : *wf) if (c >= 0 && c < eng.n_B) eng.vit_b_mark[c] |= 1U;
                        for (int c : *wb) if (c >= 0 && c < eng.n_B) eng.vit_b_mark[c] |= 2U;
                        for (int c : *wf) {
                            if (c >= 0 && c < eng.n_B && eng.vit_b_mark[c]) {
                                eng.qb_vit_scratch[c] = (eng.vit_b_mark[c] == 3U) ? 0.96 : 0.45;
                                eng.vit_b_mark[c] = 0U;
                            }
                        }
                        for (int c : *wb) {
                            if (c >= 0 && c < eng.n_B && eng.vit_b_mark[c]) {
                                eng.qb_vit_scratch[c] = 0.45;
                                eng.vit_b_mark[c] = 0U;
                            }
                        }
                    } else {
                        const auto& togs = wf ? *wf : *wb;
                        for (int c : togs) if (c >= 0 && c < eng.n_B) eng.qb_vit_scratch[c] = 0.92;
                    }
                    eng.map_b_to_a(eng.qb_vit_scratch.data(), eng.pa_vit_scratch.data());
                    pa_use = eng.pa_vit_scratch.data();
                }
            }
            build_complemented_view(pa_use);
            // The refreshed helper witness may remove every previously complemented column.
            eng.bp_A.set_priors(pa_use);
            int s2_f_it = 0;
            eng.bp_A.run_f32(sa_norm_vec.data(), 0, 0, 20, 0.625f, true, s2_f_it, false, 0, nullptr, false);
            build_bp_lookahead(eng.bp_A, 3, 0.5, 0.25, cfg.thm1_clip_mode, eng.qa_guide_scratch.data());
        }

        if (cfg.s2_guide_mode > 0) {
            int sp_it = 0;
            eng.bp_A.run_f32(sa_norm_vec.data(), 1, 1, 20, 0.625f, true, sp_it, false, 0, nullptr, false);
            build_bp_lookahead(eng.bp_A, 3, 0.5, 0.25, cfg.thm1_clip_mode, eng.qa_guide_alt_scratch.data());
        } else {
            int s2_it = 0;
            eng.bp_A.run_f32(sa_norm_vec.data(), 0, 1, 4, 0.625f, true, s2_it, false, 0, nullptr, false);
            build_bp_lookahead(eng.bp_A, 3, 0.5, 0.25, cfg.thm1_clip_mode, eng.qa_guide_scratch.data());
            std::memcpy(eng.qa_guide_alt_scratch.data(), eng.qa_guide_scratch.data(), nA_sz * sizeof(double));
        }

        GuidedSweepResult r20, r21;
        {
            std::lock_guard<std::mutex> lk0(h0->mutex);
            auto& cache0 = pm3::get_or_init_pm3_cache(*h0, aux0);
            r20 = want_inline_witness
                ? run_frontier_pm3_or_fallback<true>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s2_k, cfg.s2_delta, alpha,
                    cfg.gamma_s2, gamma_hi_s2, cfg.l_lo, cfg.l_hi)
                : run_frontier_pm3_or_fallback<false>(
                    *h0, aux0, cache0, pa_use, nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    eng.qa_guide_scratch.data(), nA_sz,
                    syndrome, cfg.s2_k, cfg.s2_delta, alpha,
                    cfg.gamma_s2, gamma_hi_s2, cfg.l_lo, cfg.l_hi);
        }
        out.transitions += r20.base.stats.transition_evals;

        {
            std::lock_guard<std::mutex> lk1(h1->mutex);
            auto& cache1 = pm3::get_or_init_pm3_cache(*h1, aux1);
            r21 = want_inline_witness
                ? run_frontier_pm3_or_fallback<true>(
                    *h1, aux1, cache1, pa_use, nA_sz,
                    eng.qa_guide_alt_scratch.data(), nA_sz,
                    eng.qa_guide_alt_scratch.data(), nA_sz,
                    syndrome, cfg.s2_k, cfg.s2_delta, alpha,
                    cfg.gamma_s2, gamma_hi_s2, cfg.l_lo, cfg.l_hi)
                : run_frontier_pm3_or_fallback<false>(
                    *h1, aux1, cache1, pa_use, nA_sz,
                    eng.qa_guide_alt_scratch.data(), nA_sz,
                    eng.qa_guide_alt_scratch.data(), nA_sz,
                    syndrome, cfg.s2_k, cfg.s2_delta, alpha,
                    cfg.gamma_s2, gamma_hi_s2, cfg.l_lo, cfg.l_hi);
        }
        out.transitions += r21.base.stats.transition_evals;
        if (hit_post_k_cap(r20.base, cfg.s2_k) || hit_post_k_cap(r21.base, cfg.s2_k)) out.hit_k_cap = 1;

        auto choose_orientation = [&](const DecodeResult& forward, const DecodeResult& reverse) {
            const DecodeResult& best = select_lane_second_wins(forward, reverse) ? reverse : forward;
            CosetEnvelope selected;
            selected.ok = best.ok;
            selected.logical_hat = best.logical_hat;
            selected.gap = best.terminal_top_log_mass_gap;
            selected.coset_max_lm = best.terminal_log_masses;
            return selected;
        };
        CosetEnvelope env_cond;
        if (cfg.use_envelope != 0) {
            std::vector<const DecodeResult*> pool = {&r20.base, &r21.base};
            if (!pa_changed_s2) {
                if (have_r15) { pool.push_back(&r15_0.base); pool.push_back(&r15_1.base); }
                if (have_r1) { pool.push_back(&r10.base); pool.push_back(&r11.base); }
            }
            env_cond = compute_coset_envelope_pm3(pool);
            out.ok = env_cond.ok;
            out.logical = env_cond.logical_hat;
        } else {
            env_cond = choose_orientation(r20.base, r21.base);
            out.ok = env_cond.ok;
            out.logical = env_cond.logical_hat;
        }

        if (!out.ok) {
            const double rescue_delta = std::max(cfg.s2_delta, 24.0);
            {
                std::lock_guard<std::mutex> lk0(h0->mutex);
                auto& cache0 = pm3::get_or_init_pm3_cache(*h0, aux0);
                r20 = want_inline_witness
                    ? run_frontier_pm3_or_fallback<true>(
                        *h0, aux0, cache0, pa_use, nA_sz,
                        pa_use, nA_sz, pa_use, nA_sz,
                        syndrome, cfg.s2_k, rescue_delta, alpha,
                        0.0, 0.0, cfg.l_lo, cfg.l_hi)
                    : run_frontier_pm3_or_fallback<false>(
                        *h0, aux0, cache0, pa_use, nA_sz,
                        pa_use, nA_sz, pa_use, nA_sz,
                        syndrome, cfg.s2_k, rescue_delta, alpha,
                        0.0, 0.0, cfg.l_lo, cfg.l_hi);
            }
            out.transitions += r20.base.stats.transition_evals;
            {
                std::lock_guard<std::mutex> lk1(h1->mutex);
                auto& cache1 = pm3::get_or_init_pm3_cache(*h1, aux1);
                r21 = want_inline_witness
                    ? run_frontier_pm3_or_fallback<true>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        pa_use, nA_sz, pa_use, nA_sz,
                        syndrome, cfg.s2_k, rescue_delta, alpha,
                        0.0, 0.0, cfg.l_lo, cfg.l_hi)
                    : run_frontier_pm3_or_fallback<false>(
                        *h1, aux1, cache1, pa_use, nA_sz,
                        pa_use, nA_sz, pa_use, nA_sz,
                        syndrome, cfg.s2_k, rescue_delta, alpha,
                        0.0, 0.0, cfg.l_lo, cfg.l_hi);
            }
            out.transitions += r21.base.stats.transition_evals;
            env_cond = cfg.use_envelope ? compute_coset_envelope_pm3({&r20.base, &r21.base})
                                        : choose_orientation(r20.base, r21.base);
            out.ok = env_cond.ok;
            out.logical = env_cond.logical_hat;
        }

        const bool lanes_disagree = (r20.base.ok && r21.base.ok && !logical_mask_eq_v3(r20.base.logical_hat, r21.base.logical_hat, n_logical_limbs));
        const bool cond_ambiguous = (env_cond.coset_max_lm.size() >= 2U && (env_cond.gap < cfg.tau_reconcile_gap || lanes_disagree));
        if (out.ok && want_inline_witness && cond_ambiguous) {
            std::vector<const GuidedSweepResult*> ws2 = {&r20, &r21};
            if (!pa_changed_s2) {
                if (have_r15) { ws2.push_back(&r15_0); ws2.push_back(&r15_1); }
                if (have_r1) { ws2.push_back(&r10); ws2.push_back(&r11); }
            }
            if (reconcile_joint_cosets_inline_pm3(
                    eng, ws2, hb0, hb1, sb_ptr, is_sb_zero,
                    cfg.b_eval_k, 24.0, alpha, cfg.thm1_clip_mode,
                    cfg.l_lo, cfg.l_hi, 8, env_cond, out.logical, out.transitions, &comp_cols, cfg.gamma_joint_b)) {
                out.reconciled = 1;
            }
        }
        if (!out.ok && fast_schedule && r10.base.ok) {
            out.ok = true;
            out.logical = r10.base.logical_hat;
            env_cond.gap = r10.base.terminal_top_log_mass_gap;
        }
        if (out.ok) {
            out.logical = apply_ell_comp(out.logical);
            out.margin = std::isnan(env_cond.gap) ? std::numeric_limits<double>::infinity() : env_cond.gap;
        } else {
            out.margin = 0.0;
        }
        out.stage = 2;
    }

    out.wall_s = now_seconds() - t0;
}

// ============================================================================
// 7. 16-Shot Lockstep SIMD `int16` (`ARM NEON int16x8x2` / Portable Scalar) Stage-0a
// ============================================================================

struct Batch16Int16Scratch {
    std::vector<std::int16_t> post16;
    std::vector<std::int16_t> c16;
    std::vector<std::uint16_t> rsyn16;
    std::vector<std::uint16_t> target_mask;
    std::vector<std::int16_t> v_row;
};

static thread_local Batch16Int16Scratch g_tls_b16;

void run_stage0_simd16_int16(
    CoupledEngine& eng,
    const CoupledWorkspace& c_aux,
    int batch_cnt,
    const unsigned char* sa_ptrs[16],
    const unsigned char* sb_ptrs[16],
    int n_logical_limbs,
    bool out_resolved[16],
    LogicalMask out_hat[16]
) {
    const int n = eng.n_A;
    const int m = eng.m_A;
    const int m_B = eng.m_B;
    const int ne = static_cast<int>(eng.bp_A.columns.size());
    if (m <= 0 || n <= 0) return;

    const int* starts = eng.bp_A.starts.data();
    int max_row_len = 0;
    for (int r = 0; r < m; ++r) {
        const int len = starts[r + 1] - starts[r];
        if (len > max_row_len) max_row_len = len;
    }

    auto& sc = g_tls_b16;
    if (static_cast<int>(sc.post16.size()) < n * 16) sc.post16.resize(static_cast<std::size_t>(n) * 16U);
    if (static_cast<int>(sc.c16.size()) < ne * 16) sc.c16.resize(static_cast<std::size_t>(ne) * 16U);
    if (static_cast<int>(sc.rsyn16.size()) < m) sc.rsyn16.resize(static_cast<std::size_t>(m));
    if (static_cast<int>(sc.target_mask.size()) < m) sc.target_mask.resize(static_cast<std::size_t>(m));
    if (static_cast<int>(sc.v_row.size()) < max_row_len * 16) sc.v_row.resize(static_cast<std::size_t>(max_row_len) * 16U);

    int sa_wt[16] = {0};
    int sb_wt[16] = {0};
    std::uint16_t active_mask = 0U;

    for (int b = 0; b < batch_cnt; ++b) {
        out_resolved[b] = false;
        out_hat[b] = LogicalMask{};
        const unsigned char* sa = sa_ptrs[b];
        const bool z = sa_is_all_zero_bytes(sa, m);
        const bool zb = (m_B == 0) || sa_is_all_zero_bytes(sb_ptrs[b], m_B);
        if (z && zb) {
            out_resolved[b] = true;
        } else {
            active_mask |= static_cast<std::uint16_t>(1U << b);
            int w = 0;
            for (int r = 0; r < m; ++r) w += (sa[r] != 0U) ? 1 : 0;
            sa_wt[b] = w;
            int wb = 0;
            const unsigned char* sb = sb_ptrs[b];
            for (int r = 0; r < m_B; ++r) wb += (sb[r] != 0U) ? 1 : 0;
            sb_wt[b] = wb;
        }
    }
    if (active_mask == 0U) return;

    std::uint16_t* target_mask = sc.target_mask.data();
    for (int r = 0; r < m; ++r) {
        std::uint16_t tm = 0U;
        for (int b = 0; b < batch_cnt; ++b) {
            if (sa_ptrs[b][r]) tm |= static_cast<std::uint16_t>(1U << b);
        }
        target_mask[r] = tm;
    }

    std::int16_t* post16 = sc.post16.data();
    std::int16_t* c16 = sc.c16.data();
    const std::int16_t* pr16 = c_aux.pr16.data();

    for (int j = 0; j < n; ++j) {
        const std::int16_t pj = pr16[j];
        std::int16_t* dst = post16 + static_cast<std::size_t>(j) * 16U;
#if defined(__aarch64__)
        const int16x8_t vp = vdupq_n_s16(pj);
        vst1q_s16(dst, vp);
        vst1q_s16(dst + 8, vp);
#else
        for (int b = 0; b < 16; ++b) dst[b] = pj;
#endif
    }
    std::memset(c16, 0, static_cast<std::size_t>(ne) * 16U * sizeof(std::int16_t));

    const int* cols = eng.bp_A.columns.data();
    std::int16_t* v_row = sc.v_row.data();

    for (int it = 1; it <= 8 && active_mask != 0U; ++it) {
        for (int r = 0; r < m; ++r) {
            const int s = starts[r], t = starts[r + 1];
            const int len = t - s;
            if (len <= 0) continue;
            const std::uint16_t tmask = target_mask[r];
#if defined(__aarch64__)
            int16x8_t mn1_lo = vdupq_n_s16(32000), mn1_hi = vdupq_n_s16(32000);
            int16x8_t mn2_lo = vdupq_n_s16(32000), mn2_hi = vdupq_n_s16(32000);
            uint16x8_t sgn_lo = vcgtq_u16(vandq_u16(vdupq_n_u16(tmask), (uint16x8_t){1,2,4,8,16,32,64,128}), vdupq_n_u16(0));
            uint16x8_t sgn_hi = vcgtq_u16(vandq_u16(vdupq_n_u16(tmask), (uint16x8_t){256,512,1024,2048,4096,8192,16384,32768}), vdupq_n_u16(0));
            int16x8_t mink_lo = vdupq_n_s16(-1), mink_hi = vdupq_n_s16(-1);

            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                const std::int16_t* p_ptr = post16 + static_cast<std::size_t>(col) * 16U;
                const std::int16_t* c_ptr = c16 + static_cast<std::size_t>(e) * 16U;
                std::int16_t* vr_ptr = v_row + static_cast<std::size_t>(k) * 16U;

                const int16x8_t ve_lo = vqsubq_s16(vld1q_s16(p_ptr), vld1q_s16(c_ptr));
                const int16x8_t ve_hi = vqsubq_s16(vld1q_s16(p_ptr + 8), vld1q_s16(c_ptr + 8));
                vst1q_s16(vr_ptr, ve_lo);
                vst1q_s16(vr_ptr + 8, ve_hi);

                sgn_lo = veorq_u16(sgn_lo, vcleq_s16(ve_lo, vdupq_n_s16(0)));
                sgn_hi = veorq_u16(sgn_hi, vcleq_s16(ve_hi, vdupq_n_s16(0)));

                const int16x8_t av_lo = vqabsq_s16(ve_lo);
                const int16x8_t av_hi = vqabsq_s16(ve_hi);
                const int16x8_t vk = vdupq_n_s16(static_cast<std::int16_t>(k));

                const uint16x8_t lt1_lo = vcltq_s16(av_lo, mn1_lo);
                mn2_lo = vbslq_s16(lt1_lo, mn1_lo, vminq_s16(mn2_lo, av_lo));
                mn1_lo = vbslq_s16(lt1_lo, av_lo, mn1_lo);
                mink_lo = vbslq_s16(lt1_lo, vk, mink_lo);

                const uint16x8_t lt1_hi = vcltq_s16(av_hi, mn1_hi);
                mn2_hi = vbslq_s16(lt1_hi, mn1_hi, vminq_s16(mn2_hi, av_hi));
                mn1_hi = vbslq_s16(lt1_hi, av_hi, mn1_hi);
                mink_hi = vbslq_s16(lt1_hi, vk, mink_hi);
            }

            const int16x8_t sm1_lo = vaddq_s16(vshrq_n_s16(mn1_lo, 1), vshrq_n_s16(mn1_lo, 2));
            const int16x8_t sm2_lo = vaddq_s16(vshrq_n_s16(mn2_lo, 1), vshrq_n_s16(mn2_lo, 2));
            const int16x8_t sm1_hi = vaddq_s16(vshrq_n_s16(mn1_hi, 1), vshrq_n_s16(mn1_hi, 2));
            const int16x8_t sm2_hi = vaddq_s16(vshrq_n_s16(mn2_hi, 1), vshrq_n_s16(mn2_hi, 2));
            const int16x8_t cap_hi = vdupq_n_s16(8192), cap_lo = vdupq_n_s16(-8192);

            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                std::int16_t* p_ptr = post16 + static_cast<std::size_t>(col) * 16U;
                std::int16_t* c_ptr = c16 + static_cast<std::size_t>(e) * 16U;
                const std::int16_t* vr_ptr = v_row + static_cast<std::size_t>(k) * 16U;

                const int16x8_t ve_lo = vld1q_s16(vr_ptr);
                const int16x8_t ve_hi = vld1q_s16(vr_ptr + 8);
                const int16x8_t vk = vdupq_n_s16(static_cast<std::int16_t>(k));

                const int16x8_t mag_lo = vbslq_s16(vceqq_s16(vk, mink_lo), sm2_lo, sm1_lo);
                const uint16x8_t es_lo = veorq_u16(sgn_lo, vcleq_s16(ve_lo, vdupq_n_s16(0)));
                int16x8_t nc_lo = vmaxq_s16(cap_lo, vminq_s16(cap_hi, vbslq_s16(es_lo, vnegq_s16(mag_lo), mag_lo)));

                const int16x8_t mag_hi = vbslq_s16(vceqq_s16(vk, mink_hi), sm2_hi, sm1_hi);
                const uint16x8_t es_hi = veorq_u16(sgn_hi, vcleq_s16(ve_hi, vdupq_n_s16(0)));
                int16x8_t nc_hi = vmaxq_s16(cap_lo, vminq_s16(cap_hi, vbslq_s16(es_hi, vnegq_s16(mag_hi), mag_hi)));

                vst1q_s16(c_ptr, nc_lo);
                vst1q_s16(c_ptr + 8, nc_hi);
                vst1q_s16(p_ptr, vqaddq_s16(ve_lo, nc_lo));
                vst1q_s16(p_ptr + 8, vqaddq_s16(ve_hi, nc_hi));
            }
#else
            std::int16_t mn1[16], mn2[16];
            int mink[16];
            std::uint16_t sgn = tmask;
            for (int b = 0; b < 16; ++b) { mn1[b] = 32000; mn2[b] = 32000; mink[b] = -1; }
            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                const std::int16_t* p_ptr = post16 + static_cast<std::size_t>(col) * 16U;
                const std::int16_t* c_ptr = c16 + static_cast<std::size_t>(e) * 16U;
                std::int16_t* vr_ptr = v_row + static_cast<std::size_t>(k) * 16U;
                for (int b = 0; b < 16; ++b) {
                    const int d = static_cast<int>(p_ptr[b]) - static_cast<int>(c_ptr[b]);
                    const std::int16_t ve = static_cast<std::int16_t>(std::clamp(d, -32000, 32000));
                    vr_ptr[b] = ve;
                    if (ve <= 0) sgn ^= static_cast<std::uint16_t>(1U << b);
                    const std::int16_t av = static_cast<std::int16_t>(std::abs(static_cast<int>(ve)));
                    if (av < mn1[b]) { mn2[b] = mn1[b]; mn1[b] = av; mink[b] = k; }
                    else if (av < mn2[b]) { mn2[b] = av; }
                }
            }
            for (int k = 0; k < len; ++k) {
                const int e = s + k;
                const int col = cols[e];
                std::int16_t* p_ptr = post16 + static_cast<std::size_t>(col) * 16U;
                std::int16_t* c_ptr = c16 + static_cast<std::size_t>(e) * 16U;
                const std::int16_t* vr_ptr = v_row + static_cast<std::size_t>(k) * 16U;
                for (int b = 0; b < 16; ++b) {
                    const std::int16_t ve = vr_ptr[b];
                    const std::int16_t mag_raw = (k == mink[b]) ? mn2[b] : mn1[b];
                    const int mag = (mag_raw >> 1) + (mag_raw >> 2);
                    const bool neg = (((sgn >> b) & 1U) ^ static_cast<unsigned>(ve <= 0)) != 0U;
                    const std::int16_t nc = static_cast<std::int16_t>(std::clamp(neg ? -mag : mag, -8192, 8192));
                    c_ptr[b] = nc;
                    p_ptr[b] = static_cast<std::int16_t>(std::clamp(static_cast<int>(ve) + static_cast<int>(nc), -32000, 32000));
                }
            }
#endif
        }

        std::memcpy(sc.rsyn16.data(), target_mask, static_cast<std::size_t>(m) * sizeof(std::uint16_t));
        for (int j = 0; j < n; ++j) {
            const std::int16_t* p_ptr = post16 + static_cast<std::size_t>(j) * 16U;
            std::uint16_t neg_m = 0U;
            for (int b = 0; b < batch_cnt; ++b) {
                if (p_ptr[b] <= 0) neg_m |= static_cast<std::uint16_t>(1U << b);
            }
            if (neg_m != 0U) {
                for (int a = eng.bp_A.cstarts[j]; a < eng.bp_A.cstarts[j + 1]; ++a) {
                    sc.rsyn16[eng.bp_A.col_rows[a]] ^= neg_m;
                }
            }
        }
        std::uint16_t any_bad = 0U;
        for (int r = 0; r < m; ++r) any_bad |= sc.rsyn16[r];

        const std::uint16_t newly_conv = active_mask & static_cast<std::uint16_t>(~any_bad);
        if (newly_conv != 0U) {
            for (int b = 0; b < batch_cnt; ++b) {
                if (!((newly_conv >> b) & 1U)) continue;
                std::int16_t min_abs = 32000;
                int w_a0 = 0;
                LogicalMask hat{};
                for (int j = 0; j < n; ++j) {
                    const std::int16_t pv = post16[static_cast<std::size_t>(j) * 16U + static_cast<std::size_t>(b)];
                    const std::int16_t ap = static_cast<std::int16_t>(std::abs(static_cast<int>(pv)));
                    if (ap < min_abs) min_abs = ap;
                    if (pv <= 0) {
                        ++w_a0;
                        const LogicalMask& lm = eng.orig_logical_masks[static_cast<std::size_t>(j)];
                        for (int l = 0; l < n_logical_limbs; ++l) hat[static_cast<std::size_t>(l)] ^= lm[static_cast<std::size_t>(l)];
                    }
                }
                const bool safe_local = (it <= 3 && w_a0 <= 18) || (w_a0 <= 16 && sa_wt[b] <= 24 && sb_wt[b] <= 20) || (w_a0 <= 10);
                if (min_abs >= 256 && safe_local) {
                    out_resolved[b] = true;
                    out_hat[b] = hat;
                    active_mask &= static_cast<std::uint16_t>(~(1U << b));
                }
            }
        }
    }
}

// ============================================================================
// 8. Python Bindings (`guided_frontier._native`)
// ============================================================================

CoupledEngine* parse_coupled_engine_v3(PyObject* cap) {
    void* raw = PyCapsule_GetPointer(cap, "corr_coupled_bp_engine");
    if (!raw) throw std::runtime_error("invalid CoupledEngine capsule");
    return static_cast<CoupledEngine*>(raw);
}

DualGuidedModel* parse_opt_guided_model_v3(PyObject* obj) {
    if (!obj || obj == Py_None) return nullptr;
    void* raw = PyCapsule_GetPointer(obj, "dw_guided_dense_model");
    if (!raw) throw std::runtime_error("invalid DualGuidedModel capsule");
    return static_cast<DualGuidedModel*>(raw);
}

PyObject* build_witness_list_py(const std::vector<pm3::PM3CosetWitness>& witnesses, int n_logical_limbs) {
    PyObject* wlist = PyList_New(static_cast<Py_ssize_t>(witnesses.size()));
    if (!wlist) return nullptr;
    for (Py_ssize_t wi = 0; wi < static_cast<Py_ssize_t>(witnesses.size()); ++wi) {
        const pm3::PM3CosetWitness& cw = witnesses[static_cast<std::size_t>(wi)];
        PyObject* lg_obj = logical_to_pylong(cw.logical, n_logical_limbs);
        PyObject* lp_obj = PyFloat_FromDouble(cw.best_branch_lp);
        PyObject* cols_obj = PyList_New(static_cast<Py_ssize_t>(cw.toggled_orig_cols.size()));
        if (!lg_obj || !lp_obj || !cols_obj) {
            Py_XDECREF(lg_obj); Py_XDECREF(lp_obj); Py_XDECREF(cols_obj); Py_DECREF(wlist);
            return nullptr;
        }
        for (Py_ssize_t ci = 0; ci < static_cast<Py_ssize_t>(cw.toggled_orig_cols.size()); ++ci) {
            PyObject* oc_obj = PyLong_FromLong(cw.toggled_orig_cols[static_cast<std::size_t>(ci)]);
            if (!oc_obj) {
                Py_DECREF(lg_obj); Py_DECREF(lp_obj); Py_DECREF(cols_obj); Py_DECREF(wlist);
                return nullptr;
            }
            PyList_SET_ITEM(cols_obj, ci, oc_obj);
        }
        PyObject* tup = PyTuple_Pack(3, lg_obj, lp_obj, cols_obj);
        Py_DECREF(lg_obj); Py_DECREF(lp_obj); Py_DECREF(cols_obj);
        if (!tup) { Py_DECREF(wlist); return nullptr; }
        PyList_SET_ITEM(wlist, wi, tup);
    }
    return wlist;
}

PyObject* py_self_test_crc32_linearity_v3(PyObject*, PyObject*) {
    const int mismatches = pm3::run_crc32_linearity_self_test();
    return Py_BuildValue(
        "{s:i,s:i}",
        "has_linear_crc", pm3::kHasLinearHardwareCRC ? 1 : 0,
        "mismatches", mismatches
    );
}

PyObject* py_self_test_track_witness_v3(PyObject*, PyObject* args) {
    PyObject *h_cap = nullptr, *phys_obj = nullptr, *guide_obj = nullptr, *syn_obj = nullptr;
    PyObject *pref_guide_obj = Py_None;
    int K = 4096;
    double Delta = 12.0, alpha = 1.0, gamma_lo = 0.35;

    if (!PyArg_ParseTuple(
            args, "OOOOid|ddO",
            &h_cap, &phys_obj, &guide_obj, &syn_obj,
            &K, &Delta, &alpha, &gamma_lo, &pref_guide_obj)) {
        return nullptr;
    }

    try {
        DualGuidedModel* h = guided_from_capsule(h_cap);
        const std::size_t n_dets = static_cast<std::size_t>(h->model->num_detectors);

        DoubleSpanOwner phys_span, guide_span, pref_span;
        phys_span.parse(phys_obj, "phys_probs");
        guide_span.parse(guide_obj, "guide_probs");
        const double* pref_ptr = guide_span.ptr;
        std::size_t pref_size = guide_span.size;
        if (pref_guide_obj != Py_None) {
            pref_span.parse(pref_guide_obj, "prefix_guide_probs");
            pref_ptr = pref_span.ptr;
            pref_size = pref_span.size;
        }

        std::array<std::uint64_t, kMaxLimbs> syndrome{};
        if (PyObject_CheckBuffer(syn_obj) || PyBytes_Check(syn_obj) || PyByteArray_Check(syn_obj)) {
            ByteSpanOwner syn_span;
            syn_span.parse(syn_obj, n_dets, "syndrome");
            for (std::size_t r = 0; r < n_dets; ++r) {
                if (syn_span.ptr[r]) syndrome[r >> 6] |= (std::uint64_t{1} << (r & 63));
            }
        } else {
            syndrome = parse_syndrome_limbs(syn_obj, h->model->n_limbs);
        }

        GuidedSweepResult res_nw, res_w;
        std::exception_ptr failure;
        int syn_mis = 0;
        int log_mis = 0;
        int order_mis = 0;
        int mass_mis = 0;
        std::uint64_t transition_diff = 0ULL;
        std::uint64_t ad_maxdiff = 0ULL;
        double max_ev_diff = 0.0;

        {
            Py_BEGIN_ALLOW_THREADS
            try {
                std::lock_guard<std::mutex> lk(h->mutex);
                FastHandleAux& aux = get_or_init_aux(*h);
                pm3::PM3HandleCache& cache = pm3::get_or_init_pm3_cache(*h, aux);
                res_nw = run_frontier_pm3_or_fallback<false>(
                    *h, aux, cache,
                    phys_span.ptr, phys_span.size,
                    guide_span.ptr, guide_span.size,
                    pref_ptr, pref_size,
                    syndrome, K, Delta, alpha, gamma_lo, gamma_lo, 64, 4096
                );
                res_w = run_frontier_pm3_or_fallback<true>(
                    *h, aux, cache,
                    phys_span.ptr, phys_span.size,
                    guide_span.ptr, guide_span.size,
                    pref_ptr, pref_size,
                    syndrome, K, Delta, alpha, gamma_lo, gamma_lo, 64, 4096
                );

                const std::uint64_t t0 = res_nw.base.stats.transition_evals;
                const std::uint64_t t1 = res_w.base.stats.transition_evals;
                transition_diff = (t0 >= t1) ? (t0 - t1) : (t1 - t0);
                const std::uint64_t a0 = res_nw.base.stats.max_post_prune_state_count;
                const std::uint64_t a1 = res_w.base.stats.max_post_prune_state_count;
                ad_maxdiff = (a0 >= a1) ? (a0 - a1) : (a1 - a0);

                if (res_nw.base.ok != res_w.base.ok || res_nw.base.logical_hat != res_w.base.logical_hat ||
                    res_nw.base.terminal_log_masses.size() != res_w.base.terminal_log_masses.size()) {
                    ++mass_mis;
                }
                if (res_nw.base.ok && res_w.base.ok) {
                    max_ev_diff = std::abs(res_nw.base.log_evidence - res_w.base.log_evidence);
                    if (max_ev_diff > 1e-12) ++mass_mis;
                    for (const auto& kv : res_nw.base.terminal_log_masses) {
                        auto it = res_w.base.terminal_log_masses.find(kv.first);
                        if (it == res_w.base.terminal_log_masses.end()) {
                            ++mass_mis;
                        } else {
                            const double d = std::abs(kv.second - it->second);
                            if (d > max_ev_diff) max_ev_diff = d;
                            if (d > 1e-12) ++mass_mis;
                        }
                    }

                    std::unordered_map<int, const Column*> orig_to_col;
                    orig_to_col.reserve(h->model->columns.size() * 2U);
                    for (const Column& c : h->model->columns) {
                        orig_to_col[c.original_column_index] = &c;
                    }

                    for (const pm3::PM3CosetWitness& cw : res_w.witness.coset_witnesses) {
                        if (!std::is_sorted(cw.toggled_orig_cols.begin(), cw.toggled_orig_cols.end())) {
                            ++order_mis;
                        }
                        std::array<std::uint64_t, kMaxLimbs> det_acc{};
                        LogicalMask log_acc{};
                        for (int oc : cw.toggled_orig_cols) {
                            auto it = orig_to_col.find(oc);
                            if (it == orig_to_col.end()) {
                                ++syn_mis;
                                continue;
                            }
                            const Column* col = it->second;
                            for (int l = 0; l < h->model->n_limbs; ++l) {
                                det_acc[static_cast<std::size_t>(l)] ^= col->toggle_detector[static_cast<std::size_t>(l)];
                            }
                            logical_xor_inplace(log_acc, col->toggle_logical, h->model->n_logical_limbs);
                        }
                        for (int l = 0; l < h->model->n_limbs; ++l) {
                            if (det_acc[static_cast<std::size_t>(l)] != syndrome[static_cast<std::size_t>(l)]) {
                                ++syn_mis;
                                break;
                            }
                        }
                        if (!logical_equal_limited(log_acc, cw.logical, h->model->n_logical_limbs)) {
                            ++log_mis;
                        }
                    }
                }
            } catch (...) {
                failure = std::current_exception();
            }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);

        PyObject* wlist = build_witness_list_py(res_w.witness.coset_witnesses, h->model->n_logical_limbs);
        if (!wlist) return nullptr;
        PyObject* hat_obj = res_w.base.ok
            ? logical_to_pylong(res_w.base.logical_hat, h->model->n_logical_limbs)
            : PyLong_FromLong(-1);
        if (!hat_obj) { Py_DECREF(wlist); return nullptr; }
        return Py_BuildValue(
            "{s:i,s:N,s:d,s:i,s:i,s:i,s:i,s:K,s:K,s:N}",
            "ok", res_w.base.ok ? 1 : 0,
            "hat", hat_obj,
            "max_ev_diff", max_ev_diff,
            "mass_mismatches", mass_mis,
            "syndrome_mismatches", syn_mis,
            "logical_mismatches", log_mis,
            "order_mismatches", order_mis,
            "transition_diff", static_cast<unsigned long long>(transition_diff),
            "ad_maxdiff", static_cast<unsigned long long>(ad_maxdiff),
            "witnesses", wlist
        );
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

// Target-only lookahead used in the paper's paired, single-forward-sweep experiment.
PyObject* py_target_bp_lookahead(PyObject*, PyObject* args) {
    PyObject *cap = nullptr, *record = nullptr;
    if (!PyArg_ParseTuple(args, "OO!", &cap, &PyBytes_Type, &record)) return nullptr;
    try {
        CoupledEngine* eng = parse_coupled_engine_v3(cap);
        auto* syndrome = reinterpret_cast<const unsigned char*>(PyBytes_AS_STRING(record));
        if (PyBytes_GET_SIZE(record) != eng->m_A ||
            std::any_of(syndrome, syndrome + eng->m_A, [](unsigned char bit) { return bit > 1; })) {
            throw std::invalid_argument("Expected one binary byte per target detector");
        }
        const auto& p = eng->priors_A_base;
        if (std::any_of(p.begin(), p.end(), [](double v) { return !(v >= 0.0 && v <= 0.5); })) {
            throw std::invalid_argument("Single-pass lookahead requires normalized target priors");
        }
        std::vector<double> q(p.size());
        std::exception_ptr failure;
        Py_BEGIN_ALLOW_THREADS
        try {
            std::lock_guard<std::mutex> lock(eng->mutex);
            int iters = 0;
            eng->bp_A.set_priors(p.data());
            eng->bp_A.run(syndrome, /*sum_product=*/0, /*serial=*/1, 20, 0.625, true, iters);
            eng->bp_A.build_guide(3, 0.5, 0.25, 1.0 - 1e-6, q.data());
            for (std::size_t j = 0; j < q.size(); ++j) q[j] = std::clamp(q[j], p[j], 0.5);
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);
        return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(q.data()),
                                         static_cast<Py_ssize_t>(q.size() * sizeof(double)));
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_ValueError, ex.what());
        return nullptr;
    }
}

PyObject* py_decode_standalone_v3(PyObject*, PyObject* args) {
    try {
        PyObject *h_cap = nullptr, *syn_limbs_obj = nullptr, *p_obj = nullptr, *q_obj = nullptr;
        int K = 512;
        double Delta = 16.0;
        double alpha = 0.8;
        double gamma_lo = 0.0;
        double gamma_hi = -1.0;
        int l_lo = 64;
        int l_hi = 4096;
        int track_witness = 0;

        if (!PyArg_ParseTuple(
                args, "OOOOid|dddiii",
                &h_cap, &syn_limbs_obj, &p_obj, &q_obj,
                &K, &Delta, &alpha, &gamma_lo, &gamma_hi, &l_lo, &l_hi, &track_witness)) {
            return nullptr;
        }
        if (gamma_hi < 0.0) gamma_hi = gamma_lo;

        DualGuidedModel* h = parse_opt_guided_model_v3(h_cap);
        if (!h) throw std::runtime_error("Invalid DualGuidedModel handle");
        const auto syndrome = parse_syndrome_limbs(syn_limbs_obj, h->model->n_limbs);

        DoubleSpanOwner p_span, q_span;
        const bool have_pq = (p_obj != Py_None && q_obj != Py_None);
        if (have_pq) {
            p_span.parse(p_obj, "priors");
            q_span.parse(q_obj, "guide_probs");
        } else {
            throw std::runtime_error("priors and guide_probs must be provided");
        }

        GuidedSweepResult res;
        double wall_s = 0.0;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            const double t0 = now_seconds();
            std::lock_guard<std::mutex> lk(h->mutex);
            FastHandleAux& aux = get_or_init_aux(*h);
            pm3::PM3HandleCache& cache = pm3::get_or_init_pm3_cache(*h, aux);
            res = track_witness
                ? run_frontier_pm3_or_fallback<true>(
                    *h, aux, cache, p_span.ptr, p_span.size, q_span.ptr, q_span.size, q_span.ptr, q_span.size,
                    syndrome, K, Delta, alpha, gamma_lo, gamma_hi, l_lo, l_hi)
                : run_frontier_pm3_or_fallback<false>(
                    *h, aux, cache, p_span.ptr, p_span.size, q_span.ptr, q_span.size, q_span.ptr, q_span.size,
                    syndrome, K, Delta, alpha, gamma_lo, gamma_hi, l_lo, l_hi);
            wall_s = now_seconds() - t0;
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        PyObject* hat_obj = res.base.ok
            ? logical_to_pylong(res.base.logical_hat, h->model->n_logical_limbs)
            : PyLong_FromLong(-1);
        if (!hat_obj) return nullptr;
        if (!track_witness) {
            return Py_BuildValue(
                "iNddKKd",
                res.base.ok ? 1 : 0, hat_obj, res.base.log_evidence, res.base.terminal_top_log_mass_gap,
                static_cast<unsigned long long>(res.base.stats.transition_evals),
                static_cast<unsigned long long>(res.base.stats.max_post_prune_state_count),
                wall_s
            );
        }
        PyObject* wlist = build_witness_list_py(res.witness.coset_witnesses, h->model->n_logical_limbs);
        if (!wlist) { Py_DECREF(hat_obj); return nullptr; }
        return Py_BuildValue(
            "iNddKKdN",
            res.base.ok ? 1 : 0, hat_obj, res.base.log_evidence, res.base.terminal_top_log_mass_gap,
            static_cast<unsigned long long>(res.base.stats.transition_evals),
            static_cast<unsigned long long>(res.base.stats.max_post_prune_state_count),
            wall_s, wlist
        );
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}

PyObject* py_decode_coupled_frontier_v3(PyObject*, PyObject* args) {
    try {
        PyObject *eng_cap = nullptr, *h0_cap = nullptr, *h1_cap = nullptr, *hb0_cap = nullptr, *hb1_cap = nullptr;
        PyObject *sa_obj = nullptr, *sb_obj = nullptr;
        GuidedDecoderConfig cfg;

        if (!PyArg_ParseTuple(
                args, "OOOOOOOddidididddddiddiiiiiiii|dddiiidd",
                &eng_cap, &h0_cap, &h1_cap, &hb0_cap, &hb1_cap,
                &sa_obj, &sb_obj,
                &cfg.l_ext_clip, &cfg.s0_margin,
                &cfg.s1_fast_k, &cfg.s1_fast_delta,
                &cfg.s1_k, &cfg.s1_delta,
                &cfg.s15_k, &cfg.s15_delta,
                &cfg.tau_margin, &cfg.tau_s2_margin, &cfg.tau_evid_diff, &cfg.tau_reconcile_gap,
                &cfg.s2_k, &cfg.s2_delta, &cfg.gamma_s2,
                &cfg.use_envelope, &cfg.s2_guide_mode, &cfg.b_rescue_mode,
                &cfg.joint_reconcile_mode, &cfg.s1_joint_reconcile, &cfg.b_eval_k,
                &cfg.thm1_clip_mode, &cfg.simd_relay_mode,
                &cfg.score_alpha, &cfg.gamma_s1, &cfg.gamma_hi_s2, &cfg.l_lo, &cfg.l_hi,
                &cfg.one_way_mode, &cfg.fast_1way_s0_margin, &cfg.gamma_joint_b)) {
            return nullptr;
        }

        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        DualGuidedModel* h0 = parse_opt_guided_model_v3(h0_cap);
        DualGuidedModel* h1 = parse_opt_guided_model_v3(h1_cap);
        DualGuidedModel* hb0 = parse_opt_guided_model_v3(hb0_cap);
        DualGuidedModel* hb1 = parse_opt_guided_model_v3(hb1_cap);
        if (!h0 || !h1) throw std::runtime_error("h0 and h1 must be valid DualGuidedModel handles");

        ByteSpanOwner sa_span, sb_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");

        SingleShotOutV3 out;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);
            decode_coupled_core(*eng, c_aux, h0, h1, hb0, hb1, sa_span.ptr, sb_span.ptr, cfg, false, out);
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        const int n_logical_limbs = h0->model->n_logical_limbs;
        PyObject* hat_obj = out.ok ? logical_to_pylong(out.logical, n_logical_limbs) : PyLong_FromLong(-1);
        if (!hat_obj) return nullptr;
        return Py_BuildValue(
            "iNiiiiKd", out.ok ? 1 : 0, hat_obj, out.stage, out.b_conv, out.reconciled, out.hit_k_cap,
            static_cast<unsigned long long>(out.transitions), out.wall_s
        );
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}

PyObject* py_decode_coupled_frontier_batch_v3(PyObject*, PyObject* args) {
    try {
        PyObject *eng_cap = nullptr, *h0_cap = nullptr, *h1_cap = nullptr, *hb0_cap = nullptr, *hb1_cap = nullptr;
        PyObject *sa_2d_obj = nullptr, *sb_2d_obj = nullptr;
        PyObject *out_hat_obj = nullptr, *out_ok_obj = nullptr, *out_stage_obj = nullptr;
        GuidedDecoderConfig cfg;
        int use_simd16_s0 = 1;

        if (!PyArg_ParseTuple(
                args, "OOOOOOOOOOddidididddddiddiiiiiiiii|dddiiidd",
                &eng_cap, &h0_cap, &h1_cap, &hb0_cap, &hb1_cap,
                &sa_2d_obj, &sb_2d_obj,
                &out_hat_obj, &out_ok_obj, &out_stage_obj,
                &cfg.l_ext_clip, &cfg.s0_margin,
                &cfg.s1_fast_k, &cfg.s1_fast_delta,
                &cfg.s1_k, &cfg.s1_delta,
                &cfg.s15_k, &cfg.s15_delta,
                &cfg.tau_margin, &cfg.tau_s2_margin, &cfg.tau_evid_diff, &cfg.tau_reconcile_gap,
                &cfg.s2_k, &cfg.s2_delta, &cfg.gamma_s2,
                &cfg.use_envelope, &cfg.s2_guide_mode, &cfg.b_rescue_mode,
                &cfg.joint_reconcile_mode, &cfg.s1_joint_reconcile, &cfg.b_eval_k,
                &cfg.thm1_clip_mode, &cfg.simd_relay_mode, &use_simd16_s0,
                &cfg.score_alpha, &cfg.gamma_s1, &cfg.gamma_hi_s2, &cfg.l_lo, &cfg.l_hi,
                &cfg.one_way_mode, &cfg.fast_1way_s0_margin, &cfg.gamma_joint_b)) {
            return nullptr;
        }

        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        DualGuidedModel* h0 = parse_opt_guided_model_v3(h0_cap);
        DualGuidedModel* h1 = parse_opt_guided_model_v3(h1_cap);
        DualGuidedModel* hb0 = parse_opt_guided_model_v3(hb0_cap);
        DualGuidedModel* hb1 = parse_opt_guided_model_v3(hb1_cap);
        if (!h0 || !h1) throw std::runtime_error("h0 and h1 must be valid DualGuidedModel handles");
        if (h0->model->n_logical_limbs != 1 || h1->model->n_logical_limbs != 1 ||
            h0->model->num_observables < 0 || h0->model->num_observables > 63 ||
            h1->model->num_observables < 0 || h1->model->num_observables > 63) {
            PyErr_Format(
                PyExc_ValueError,
                "Batch decoder requires n_logical_limbs == 1 and num_observables <= 63 for int64 out_hat "
                "(got n_logical_limbs=(%d,%d), num_observables=(%d,%d))",
                h0->model->n_logical_limbs, h1->model->n_logical_limbs,
                h0->model->num_observables, h1->model->num_observables
            );
            return nullptr;
        }

        Py_buffer sa_buf{}, sb_buf{}, hat_buf{}, ok_buf{}, st_buf{};
        if (PyObject_GetBuffer(sa_2d_obj, &sa_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) return nullptr;
        if (PyObject_GetBuffer(sb_2d_obj, &sb_buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) { PyBuffer_Release(&sa_buf); return nullptr; }
        if (PyObject_GetBuffer(out_hat_obj, &hat_buf, PyBUF_WRITABLE | PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
            PyBuffer_Release(&sb_buf); PyBuffer_Release(&sa_buf); return nullptr;
        }
        if (PyObject_GetBuffer(out_ok_obj, &ok_buf, PyBUF_WRITABLE | PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
            PyBuffer_Release(&hat_buf); PyBuffer_Release(&sb_buf); PyBuffer_Release(&sa_buf); return nullptr;
        }
        if (PyObject_GetBuffer(out_stage_obj, &st_buf, PyBUF_WRITABLE | PyBUF_ND | PyBUF_C_CONTIGUOUS) != 0) {
            PyBuffer_Release(&ok_buf); PyBuffer_Release(&hat_buf); PyBuffer_Release(&sb_buf); PyBuffer_Release(&sa_buf); return nullptr;
        }

        if (sa_buf.ndim != 2 || sb_buf.ndim != 2 ||
            sa_buf.itemsize != 1 || sb_buf.itemsize != 1 ||
            sa_buf.shape[0] < 0 || sa_buf.shape[0] > std::numeric_limits<int>::max() ||
            sa_buf.shape[1] != eng->m_A || sb_buf.shape[0] != sa_buf.shape[0] || sb_buf.shape[1] != eng->m_B ||
            hat_buf.ndim != 1 || ok_buf.ndim != 1 || st_buf.ndim != 1 ||
            hat_buf.itemsize != 8 || ok_buf.itemsize != 1 || st_buf.itemsize != 1 ||
            hat_buf.shape[0] < sa_buf.shape[0] || ok_buf.shape[0] < sa_buf.shape[0] || st_buf.shape[0] < sa_buf.shape[0]) {
            PyBuffer_Release(&st_buf); PyBuffer_Release(&ok_buf); PyBuffer_Release(&hat_buf);
            PyBuffer_Release(&sb_buf); PyBuffer_Release(&sa_buf);
            PyErr_SetString(PyExc_ValueError, "Batch buffer shape/ndim/dtype mismatch");
            return nullptr;
        }
        const int N = static_cast<int>(sa_buf.shape[0]);

        const auto* sa_base = static_cast<const unsigned char*>(sa_buf.buf);
        const auto* sb_base = static_cast<const unsigned char*>(sb_buf.buf);
        auto* out_hat = static_cast<std::int64_t*>(hat_buf.buf);
        auto* out_ok = static_cast<std::uint8_t*>(ok_buf.buf);
        auto* out_stage = static_cast<std::uint8_t*>(st_buf.buf);

        double wall_s = 0.0;
        std::uint64_t tot_trans = 0ULL;
        int n_s0_simd = 0;
        std::exception_ptr failure = nullptr;

        Py_BEGIN_ALLOW_THREADS
        try {
            const double t0 = now_seconds();
            const int n_logical_limbs = h0->model->n_logical_limbs;
            CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);
            {
                std::lock_guard<std::mutex> lock_eng(eng->mutex);
                eng->ensure_orig_logical(*h0->model);
            }

            for (int base = 0; base < N; base += 16) {
                const int cnt = std::min(16, N - base);
                bool resolved[16] = {false};
                LogicalMask hats[16]{};

                const bool do_uncoupled_simd16 = (use_simd16_s0 != 0) && (cfg.one_way_mode <= 0) && (cfg.s0_margin >= 0.0);
                if (do_uncoupled_simd16) {
                    const unsigned char* sa_ptrs[16] = {nullptr};
                    const unsigned char* sb_ptrs[16] = {nullptr};
                    for (int b = 0; b < cnt; ++b) {
                        sa_ptrs[b] = sa_base + static_cast<std::size_t>(base + b) * static_cast<std::size_t>(eng->m_A);
                        sb_ptrs[b] = sb_base + static_cast<std::size_t>(base + b) * static_cast<std::size_t>(eng->m_B);
                    }
                    run_stage0_simd16_int16(*eng, c_aux, cnt, sa_ptrs, sb_ptrs, n_logical_limbs, resolved, hats);
                }

                for (int b = 0; b < cnt; ++b) {
                    const int idx = base + b;
                    if (resolved[b]) {
                        out_ok[idx] = 1U;
                        out_stage[idx] = 0U;
                        out_hat[idx] = static_cast<std::int64_t>(hats[b][0]);
                        ++n_s0_simd;
                    } else {
                        SingleShotOutV3 so;
                        decode_coupled_core(
                            *eng, c_aux, h0, h1, hb0, hb1,
                            sa_base + static_cast<std::size_t>(idx) * static_cast<std::size_t>(eng->m_A),
                            sb_base + static_cast<std::size_t>(idx) * static_cast<std::size_t>(eng->m_B),
                            cfg, do_uncoupled_simd16, so
                        );
                        out_ok[idx] = so.ok ? 1U : 0U;
                        out_stage[idx] = static_cast<std::uint8_t>(so.stage);
                        out_hat[idx] = so.ok ? static_cast<std::int64_t>(so.logical[0]) : -1LL;
                        tot_trans += so.transitions;
                    }
                }
            }
            wall_s = now_seconds() - t0;
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS

        PyBuffer_Release(&st_buf); PyBuffer_Release(&ok_buf); PyBuffer_Release(&hat_buf);
        PyBuffer_Release(&sb_buf); PyBuffer_Release(&sa_buf);
        if (failure) std::rethrow_exception(failure);
        return Py_BuildValue("diK", wall_s, n_s0_simd, static_cast<unsigned long long>(tot_trans));
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}


PyObject* py_decode_coupled_frontier_v4(PyObject*, PyObject* args) {
    try {
        PyObject *eng_cap = nullptr, *h0_cap = nullptr, *h1_cap = nullptr, *hb0_cap = nullptr, *hb1_cap = nullptr;
        PyObject *sa_obj = nullptr, *sb_obj = nullptr;
        GuidedDecoderConfig cfg;

        if (!PyArg_ParseTuple(
                args, "OOOOOOOddidididddddiddiiiiiiii|dddiiidd",
                &eng_cap, &h0_cap, &h1_cap, &hb0_cap, &hb1_cap,
                &sa_obj, &sb_obj,
                &cfg.l_ext_clip, &cfg.s0_margin,
                &cfg.s1_fast_k, &cfg.s1_fast_delta,
                &cfg.s1_k, &cfg.s1_delta,
                &cfg.s15_k, &cfg.s15_delta,
                &cfg.tau_margin, &cfg.tau_s2_margin, &cfg.tau_evid_diff, &cfg.tau_reconcile_gap,
                &cfg.s2_k, &cfg.s2_delta, &cfg.gamma_s2,
                &cfg.use_envelope, &cfg.s2_guide_mode, &cfg.b_rescue_mode,
                &cfg.joint_reconcile_mode, &cfg.s1_joint_reconcile, &cfg.b_eval_k,
                &cfg.thm1_clip_mode, &cfg.simd_relay_mode,
                &cfg.score_alpha, &cfg.gamma_s1, &cfg.gamma_hi_s2, &cfg.l_lo, &cfg.l_hi,
                &cfg.one_way_mode, &cfg.fast_1way_s0_margin, &cfg.gamma_joint_b)) {
            return nullptr;
        }

        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        DualGuidedModel* h0 = parse_opt_guided_model_v3(h0_cap);
        DualGuidedModel* h1 = parse_opt_guided_model_v3(h1_cap);
        DualGuidedModel* hb0 = parse_opt_guided_model_v3(hb0_cap);
        DualGuidedModel* hb1 = parse_opt_guided_model_v3(hb1_cap);
        if (!h0 || !h1) throw std::runtime_error("h0 and h1 must be valid DualGuidedModel handles");

        ByteSpanOwner sa_span, sb_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        if (cfg.one_way_mode >= 0 && eng->m_B > 0) {
            sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");
        } else if (sb_obj != Py_None) {
            sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");
        }

        SingleShotOutV3 out;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);
            decode_coupled_core(*eng, c_aux, h0, h1, hb0, hb1, sa_span.ptr, sb_span.ptr, cfg, false, out);
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        const int n_logical_limbs = h0->model->n_logical_limbs;
        PyObject* hat_obj = out.ok ? logical_to_pylong(out.logical, n_logical_limbs) : PyLong_FromLong(-1);
        if (!hat_obj) return nullptr;
        return Py_BuildValue(
            "iNiiiiKdd", out.ok ? 1 : 0, hat_obj, out.stage, out.b_conv, out.reconciled, out.hit_k_cap,
            static_cast<unsigned long long>(out.transitions), out.wall_s, out.margin
        );
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}


PyObject* py_condition_one_way_native(PyObject*, PyObject* args) {
    PyObject *eng_cap = nullptr, *sb_obj = nullptr;
    int bp_iters = 20;
    double l_ext_clip = 35.0;
    double clip_lo = 1e-12;
    double clip_hi = 1.0 - 1e-12;
    int schedule = 1;      // 1 = check-serial (fast Block-4 vectorized f32), 0 = parallel flooding
    int early_stop = 1;
    int use_relay = 0;
    int use_f32 = 1;       // 1 = fast f32 sum-product, 0 = double-precision exact reference
    if (!PyArg_ParseTuple(
            args, "OO|idddiiii",
            &eng_cap, &sb_obj, &bp_iters, &l_ext_clip, &clip_lo, &clip_hi,
            &schedule, &early_stop, &use_relay, &use_f32)) {
        return nullptr;
    }
    try {
        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        ByteSpanOwner sb_span;
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");

        std::vector<double> r_out(static_cast<std::size_t>(eng->n_A));
        int b_rw = 0;
        int b_iters = 0;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            std::lock_guard<std::mutex> lk(eng->mutex);
            if (eng->m_B == 0 || eng->n_B == 0 || sa_is_all_zero_bytes(sb_span.ptr, eng->m_B)) {
                std::memcpy(r_out.data(), eng->priors_A_base.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                for (double& v : r_out) v = std::min(clip_hi, std::max(clip_lo, v));
            } else {
                CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);
                if (use_f32 != 0) {
                    b_rw = c_aux.bp_B_base.run_f32(
                        sb_span.ptr, /*sum_product=*/1, /*schedule=*/schedule,
                        /*max_iters=*/bp_iters, /*scale_f=*/1.0f,
                        /*early_stop=*/(early_stop != 0), b_iters,
                        /*use_min_rw_snapshot=*/false, /*stall_limit=*/0,
                        /*custom_prior_f32=*/nullptr, /*sync_double_post=*/false
                    );
                } else {
                    b_rw = c_aux.bp_B_base.run(
                        sb_span.ptr, /*sum_product=*/1, /*schedule=*/schedule,
                        /*max_iters=*/bp_iters, /*scale=*/1.0,
                        /*early_stop=*/(early_stop != 0), b_iters,
                        /*use_min_rw_snapshot=*/false, /*stall_limit=*/0
                    );
                }
                if (b_rw > 0 && use_relay != 0) {
                    if (use_f32 != 0) {
                        for (int j = 0; j < eng->n_B; ++j) {
                            eng->l_chk_b_scratch[static_cast<std::size_t>(j)] =
                                static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)]) -
                                c_aux.bp_B_base.prior[static_cast<std::size_t>(j)];
                        }
                    } else {
                        for (int j = 0; j < eng->n_B; ++j) {
                            c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)] =
                                static_cast<float>(c_aux.bp_B_base.post[static_cast<std::size_t>(j)]);
                            eng->l_chk_b_scratch[static_cast<std::size_t>(j)] =
                                c_aux.bp_B_base.post[static_cast<std::size_t>(j)] -
                                c_aux.bp_B_base.prior[static_cast<std::size_t>(j)];
                        }
                        c_aux.bp_B_base.last_run_f32 = true;
                    }
                    const int rw_rel = run_relay8_lockstep_f32(c_aux.bp_B_base, sb_span.ptr, b_rw, 24, 3, 0xB0B0ULL);
                    if (rw_rel == 0 && c_aux.bp_B_base.relay_n_conv > 0) {
                        b_rw = 0;
                        c_aux.bp_B_base.build_relay_soft_extrinsic(
                            eng->priors_B_base.data(), eng->l_prior_B_base.data(), eng->l_chk_b_scratch.data(),
                            l_ext_clip, eng->qb_scratch.data(), 0.90
                        );
                    } else {
                        for (int j = 0; j < eng->n_B; ++j) {
                            const double raw_p = (use_f32 != 0)
                                ? static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)])
                                : c_aux.bp_B_base.post[static_cast<std::size_t>(j)];
                            const double lt = std::min(l_ext_clip, std::max(-l_ext_clip, raw_p));
                            eng->qb_scratch[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                        }
                    }
                } else if (use_f32 != 0) {
                    for (int j = 0; j < eng->n_B; ++j) {
                        const double lt = std::min(
                            l_ext_clip,
                            std::max(-l_ext_clip, static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)]))
                        );
                        eng->qb_scratch[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                    }
                } else {
                    for (int j = 0; j < eng->n_B; ++j) {
                        const double lt = std::min(l_ext_clip, std::max(-l_ext_clip, c_aux.bp_B_base.post[static_cast<std::size_t>(j)]));
                        eng->qb_scratch[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                    }
                }
                // Exact Bayes B -> A mapping with caller clip bounds
                const double* qb = eng->qb_scratch.data();
                for (int j = 0; j < eng->n_A; ++j) {
                    double odd = 0.0;
                    const int s = eng->ca_starts[static_cast<std::size_t>(j)];
                    const int t = eng->ca_starts[static_cast<std::size_t>(j + 1)];
                    for (int k = s; k < t; ++k) {
                        const int bc = eng->ca_bcol[static_cast<std::size_t>(k)];
                        double pm = eng->ca_p[static_cast<std::size_t>(k)];
                        if (bc >= 0) {
                            const double q = qb[bc];
                            pm = q * eng->ca_eb1[static_cast<std::size_t>(k)]
                               + (1.0 - q) * eng->ca_eb0[static_cast<std::size_t>(k)];
                        }
                        odd += (1.0 - 2.0 * odd) * pm;
                    }
                    r_out[static_cast<std::size_t>(j)] = std::min(clip_hi, std::max(clip_lo, odd));
                }
            }
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        PyObject* r_bytes = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(r_out.data()),
            static_cast<Py_ssize_t>(r_out.size() * sizeof(double))
        );
        if (!r_bytes) return nullptr;
        return Py_BuildValue("Nii", r_bytes, (b_rw == 0) ? 1 : 0, b_iters);
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}

PyObject* py_helper_bp_posteriors_native(PyObject*, PyObject* args) {
    PyObject *eng_cap = nullptr, *sb_obj = nullptr;
    int bp_iters = 20;
    double l_ext_clip = 35.0;
    int schedule = 1;
    int early_stop = 1;
    int use_relay = 0;
    int use_f32 = 1;
    if (!PyArg_ParseTuple(
            args, "OO|idiiii",
            &eng_cap, &sb_obj, &bp_iters, &l_ext_clip,
            &schedule, &early_stop, &use_relay, &use_f32)) {
        return nullptr;
    }
    try {
        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        ByteSpanOwner sb_span;
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");

        std::vector<double> qb_out(static_cast<std::size_t>(eng->n_B));
        int b_rw = 0;
        int b_iters = 0;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            std::lock_guard<std::mutex> lk(eng->mutex);
            if (eng->m_B == 0 || eng->n_B == 0) {
                std::fill(qb_out.begin(), qb_out.end(), 0.0);
            } else {
                CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);
                if (use_f32 != 0) {
                    b_rw = c_aux.bp_B_base.run_f32(
                        sb_span.ptr, /*sum_product=*/1, /*schedule=*/schedule,
                        /*max_iters=*/bp_iters, /*scale_f=*/1.0f,
                        /*early_stop=*/(early_stop != 0), b_iters,
                        /*use_min_rw_snapshot=*/false, /*stall_limit=*/0,
                        /*custom_prior_f32=*/nullptr, /*sync_double_post=*/false
                    );
                } else {
                    b_rw = c_aux.bp_B_base.run(
                        sb_span.ptr, /*sum_product=*/1, /*schedule=*/schedule,
                        /*max_iters=*/bp_iters, /*scale=*/1.0,
                        /*early_stop=*/(early_stop != 0), b_iters,
                        /*use_min_rw_snapshot=*/false, /*stall_limit=*/0
                    );
                }
                if (b_rw > 0 && use_relay != 0) {
                    if (use_f32 != 0) {
                        for (int j = 0; j < eng->n_B; ++j) {
                            eng->l_chk_b_scratch[static_cast<std::size_t>(j)] =
                                static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)]) -
                                c_aux.bp_B_base.prior[static_cast<std::size_t>(j)];
                        }
                    } else {
                        for (int j = 0; j < eng->n_B; ++j) {
                            c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)] =
                                static_cast<float>(c_aux.bp_B_base.post[static_cast<std::size_t>(j)]);
                            eng->l_chk_b_scratch[static_cast<std::size_t>(j)] =
                                c_aux.bp_B_base.post[static_cast<std::size_t>(j)] -
                                c_aux.bp_B_base.prior[static_cast<std::size_t>(j)];
                        }
                        c_aux.bp_B_base.last_run_f32 = true;
                    }
                    const int rw_rel = run_relay8_lockstep_f32(c_aux.bp_B_base, sb_span.ptr, b_rw, 24, 3, 0xB0B0ULL);
                    if (rw_rel == 0 && c_aux.bp_B_base.relay_n_conv > 0) {
                        b_rw = 0;
                        c_aux.bp_B_base.build_relay_soft_extrinsic(
                            eng->priors_B_base.data(), eng->l_prior_B_base.data(), eng->l_chk_b_scratch.data(),
                            l_ext_clip, qb_out.data(), 0.90
                        );
                    } else {
                        for (int j = 0; j < eng->n_B; ++j) {
                            const double raw_p = (use_f32 != 0)
                                ? static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)])
                                : c_aux.bp_B_base.post[static_cast<std::size_t>(j)];
                            const double lt = std::min(l_ext_clip, std::max(-l_ext_clip, raw_p));
                            qb_out[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                        }
                    }
                } else if (use_f32 != 0) {
                    for (int j = 0; j < eng->n_B; ++j) {
                        const double lt = std::min(
                            l_ext_clip,
                            std::max(-l_ext_clip, static_cast<double>(c_aux.bp_B_base.post_f32[static_cast<std::size_t>(j)]))
                        );
                        qb_out[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                    }
                } else {
                    for (int j = 0; j < eng->n_B; ++j) {
                        const double lt = std::min(l_ext_clip, std::max(-l_ext_clip, c_aux.bp_B_base.post[static_cast<std::size_t>(j)]));
                        qb_out[static_cast<std::size_t>(j)] = 1.0 / (1.0 + std::exp(lt));
                    }
                }
            }
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        PyObject* q_bytes = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(qb_out.data()),
            static_cast<Py_ssize_t>(qb_out.size() * sizeof(double))
        );
        if (!q_bytes) return nullptr;
        return Py_BuildValue("Nii", q_bytes, (b_rw == 0) ? 1 : 0, b_iters);
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}


PyObject* py_screen_target_bp_native(PyObject*, PyObject* args) {
    PyObject *eng_cap = nullptr, *sa_obj = nullptr;
    int max_iters = 80;
    double scale = 0.85;
    int sum_product = 0;
    double min_margin = 0.0;
    if (!PyArg_ParseTuple(
            args, "OO|idid",
            &eng_cap, &sa_obj, &max_iters, &scale, &sum_product, &min_margin)) {
        return nullptr;
    }
    try {
        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        ByteSpanOwner sa_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");

        int converged = 0;
        int iters = 0;
        double out_margin = 0.0;
        std::vector<std::int32_t> toggled_cols;
        std::exception_ptr failure = nullptr;
        Py_BEGIN_ALLOW_THREADS
        try {
            bool can_zero_exit = false;
            double zero_min_l0 = std::numeric_limits<double>::infinity();
            if (eng->a_base_all_positive && sa_is_all_zero_bytes(sa_span.ptr, eng->m_A)) {
                for (int j = 0; j < eng->n_A; ++j) {
                    const double lv = eng->l_prior_A_base[static_cast<std::size_t>(j)];
                    if (lv < zero_min_l0) zero_min_l0 = lv;
                }
                if (zero_min_l0 >= min_margin) can_zero_exit = true;
            }
            if (can_zero_exit) {
                converged = 1;
                iters = 0;
                out_margin = zero_min_l0;
            } else {
                std::lock_guard<std::mutex> lk(eng->mutex);
                const int rw = eng->bp_A.run_f32(
                    sa_span.ptr, sum_product, /*schedule=*/1, max_iters,
                    static_cast<float>(scale), /*early_stop=*/true, iters,
                    /*use_min_rw_snapshot=*/false, /*stall_limit=*/0,
                    eng->l_prior_A_base_f32.data(), /*sync_double_post=*/false,
                    /*custom_all_pos=*/false, static_cast<float>(min_margin)
                );
                if (rw == 0) {
                    float min_abs = std::numeric_limits<float>::infinity();
                    for (int j = 0; j < eng->n_A; ++j) {
                        const float pv = eng->bp_A.post_f32[static_cast<std::size_t>(j)];
                        const float ap = std::abs(pv);
                        if (ap < min_abs) min_abs = ap;
                        if (pv <= 0.0f) toggled_cols.push_back(static_cast<std::int32_t>(j));
                    }
                    if (static_cast<double>(min_abs) >= min_margin) {
                        converged = 1;
                        out_margin = static_cast<double>(min_abs);
                    } else {
                        toggled_cols.clear();
                    }
                }
            }
        } catch (...) {
            failure = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (failure) std::rethrow_exception(failure);

        PyObject* cols_bytes = PyBytes_FromStringAndSize(
            reinterpret_cast<const char*>(toggled_cols.data()),
            static_cast<Py_ssize_t>(toggled_cols.size() * sizeof(std::int32_t))
        );
        if (!cols_bytes) return nullptr;
        return Py_BuildValue("iNid", converged, cols_bytes, iters, out_margin);
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}


PyObject* py_audit_v4_oneway_cor1_invariants(PyObject*, PyObject* args) {
    PyObject *eng_cap = nullptr, *sa_obj = nullptr, *sb_obj = nullptr;
    double l_ext_clip = 11.512925464970229;
    int thm1_clip_mode = 2;
    int simd_relay_mode = 1;
    if (!PyArg_ParseTuple(args, "OOO|dii", &eng_cap, &sa_obj, &sb_obj, &l_ext_clip, &thm1_clip_mode, &simd_relay_mode)) {
        return nullptr;
    }
    try {
        CoupledEngine* eng = parse_coupled_engine_v3(eng_cap);
        ByteSpanOwner sa_span, sb_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");
        std::lock_guard<std::mutex> lk(eng->mutex);
        CoupledWorkspace& c_aux = get_or_init_coupled_aux(*eng);

        const bool is_sb_zero = sa_is_all_zero_bytes(sb_span.ptr, eng->m_B);
        const double* pa_raw = is_sb_zero ? eng->pa_given_sb_zero.data() : eng->pa_scratch.data();
        if (!is_sb_zero) {
            int b_it = 0;
            int b_rw = c_aux.bp_B_base.run_f32(sb_span.ptr, 1, 1, 20, 0.625f, true, b_it, true, 0, nullptr, false);
            if (b_rw == 0) {
                for (int bc : eng->coupled_cols_B) {
                    const double l_chk = static_cast<double>(c_aux.bp_B_base.post_f32[bc]) - c_aux.bp_B_base.prior[bc];
                    const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, eng->l_prior_B_base[bc] + l_chk));
                    eng->qb_scratch[bc] = guided_sigmoid_neg(l_tot);
                }
            } else {
                for (int j = 0; j < eng->n_B; ++j) eng->l_chk_b_scratch[j] = static_cast<double>(c_aux.bp_B_base.post_f32[j]) - c_aux.bp_B_base.prior[j];
                const int rw_rel = (simd_relay_mode > 0)
                    ? run_relay8_lockstep_f32(c_aux.bp_B_base, sb_span.ptr, b_rw, 24, 3, 0xB0B0ULL)
                    : c_aux.bp_B_base.run_relay_rescue_f32(sb_span.ptr, b_rw, 8, 24, 3, 0xB0B0ULL);
                if (rw_rel == 0 && c_aux.bp_B_base.relay_n_conv > 0) {
                    c_aux.bp_B_base.build_relay_soft_extrinsic(eng->priors_B_base.data(), eng->l_prior_B_base.data(), eng->l_chk_b_scratch.data(), l_ext_clip, eng->qb_scratch.data(), 0.90);
                } else {
                    for (int bc : eng->coupled_cols_B) eng->qb_scratch[bc] = guided_sigmoid_neg(std::min(l_ext_clip, std::max(-l_ext_clip, eng->l_prior_B_base[bc] + eng->l_chk_b_scratch[bc])));
                }
            }
            eng->map_b_to_a(eng->qb_scratch.data(), eng->pa_scratch.data());
        }

        std::vector<double> pa_norm(static_cast<std::size_t>(eng->n_A));
        std::vector<unsigned char> sa_norm(sa_span.ptr, sa_span.ptr + eng->m_A);
        int n_comp = 0;
        double max_pa_norm = 0.0;
        for (int j = 0; j < eng->n_A; ++j) {
            const double pv = pa_raw[j];
            if (pv > 0.5) {
                ++n_comp;
                pa_norm[static_cast<std::size_t>(j)] = 1.0 - pv;
                const int cs = eng->bp_A.cstarts[static_cast<std::size_t>(j)];
                const int ce = eng->bp_A.cstarts[static_cast<std::size_t>(j + 1)];
                for (int e = cs; e < ce; ++e) sa_norm[static_cast<std::size_t>(eng->bp_A.col_rows[static_cast<std::size_t>(e)])] ^= 1U;
            } else {
                pa_norm[static_cast<std::size_t>(j)] = pv;
            }
            if (pa_norm[static_cast<std::size_t>(j)] > max_pa_norm) max_pa_norm = pa_norm[static_cast<std::size_t>(j)];
        }
        update_coupled_priors(
            eng->bp_A, eng->pa_given_sb_zero.data(), eng->l_prior_A_sb_zero.data(),
            pa_norm.data(), eng->coupled_cols_A, 2, eng->l_prior_A_sb_zero_f32.data()
        );
        int s1_it = 0;
        eng->bp_A.run_f32(sa_norm.data(), 0, 0, 20, 0.625f, true, s1_it, false, 0, nullptr, false);
        build_bp_lookahead(eng->bp_A, 3, 0.5, 0.25, thm1_clip_mode, eng->qa_guide_scratch.data());

        double max_q = 0.0;
        int n_viol_lo = 0, n_viol_hi = 0;
        for (int j = 0; j < eng->n_A; ++j) {
            const double pv = pa_norm[static_cast<std::size_t>(j)];
            const double qv = eng->qa_guide_scratch[static_cast<std::size_t>(j)];
            if (qv > max_q) max_q = qv;
            if (qv + 1e-12 < pv) ++n_viol_lo;
            if (qv - 1e-12 > 0.5) ++n_viol_hi;
        }
        PyObject* pa_bytes = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(pa_norm.data()), static_cast<Py_ssize_t>(pa_norm.size() * sizeof(double)));
        if (!pa_bytes) return nullptr;
        return Py_BuildValue("Nidiii", pa_bytes, n_comp, max_pa_norm, n_viol_lo, n_viol_hi, (max_q <= 0.5 + 1e-12) ? 1 : 0);
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_RuntimeError, ex.what());
        return nullptr;
    }
}

PyMethodDef kGuidedMethods[] = {
    {"make_guided_model", py_make_corr_guided_model_v3, METH_VARARGS, "Create DualGuidedModel handle with PM3 cache cleanup."},
    {"make_coupled_bp_engine", py_make_coupled_bp_engine_v3, METH_VARARGS, "Create CoupledEngine handle with workspace cleanup."},
    {"self_test_crc32_linearity", py_self_test_crc32_linearity_v3, METH_NOARGS, "Verify GF(2) linearity of dual-CRC64 hash."},
    {"self_test_track_witness", py_self_test_track_witness_v3, METH_VARARGS, "Verify TrackWitness=true matches TrackWitness=false and reconstructs witnesses."},
    {"target_bp_lookahead", py_target_bp_lookahead, METH_VARARGS, "Compute clipped target BP lookahead for a single forward sweep."},
    {"decode_standalone_v3", py_decode_standalone_v3, METH_VARARGS, "Standalone single-sector Pure-Mass v3 (with optional TrackWitness)."},
    {"decode_coupled_frontier_v3", py_decode_coupled_frontier_v3, METH_VARARGS, "Single-shot guided pure-mass Frontier decoder (8-tuple)."},
    {"decode_coupled_frontier_v4", py_decode_coupled_frontier_v4, METH_VARARGS, "Single-shot guided pure-mass Frontier decoder with soft margin (9-tuple; supports one_way_mode=-1 target-only)."},
    {"decode_coupled_frontier_batch_v3", py_decode_coupled_frontier_batch_v3, METH_VARARGS, "Batched 16-shot SIMD16 Stage-0 + Pure-Mass v3 guided Frontier decoder."},
    {"condition_one_way_native", py_condition_one_way_native, METH_VARARGS, "Thread-safe C++ strictly one-way s_B sum-product BP conditioner (zero s_A input)."},
    {"helper_bp_posteriors_native", py_helper_bp_posteriors_native, METH_VARARGS, "Thread-safe C++ helper-sector s_B sum-product BP posterior extractor."},
    {"screen_target_bp_native", py_screen_target_bp_native, METH_VARARGS, "Thread-safe C++ fast target-sector BP pre-screen on (D_A, priors_A, s_A)."},
    {"audit_v4_oneway_cor1_invariants", py_audit_v4_oneway_cor1_invariants, METH_VARARGS, "Check oriented one-way priors and BP guide clipping against the physical-prior floor."},
    {"v2_make_e2w_engine", gf_v2::py_v2_make_e2w_engine, METH_VARARGS, "Create standalone Guided-Frontier v2.0.1 SimpleE2WEngine handle."},
    {"v2_make_kikuchi_plan", gf_v2::py_v2_make_kikuchi_plan, METH_VARARGS, "Create block-structured KikuchiPlan handle for Guided-Frontier v2.0.1."},
    {"v2_make_kikuchi_remap", gf_v2::py_v2_make_kikuchi_remap, METH_VARARGS, "Create cavity remap between two KikuchiPlan orientations."},
    {"v2_stage0_screen", gf_v2::py_v2_stage0_screen, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-0 D_B->D_A NMS pre-screen."},
    {"v2_condition", gf_v2::py_v2_condition, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-1 E2W/1W/marginal conditioning."},
    {"v2_check_helper_constraints", gf_v2::py_v2_check_helper_constraints, METH_VARARGS, "Thread-safe exact GF(2) helper feasibility and hard-target-constraint check."},
    {"v2_map_one_way_oriented", gf_v2::py_v2_map_one_way_oriented, METH_VARARGS, "Thread-safe exact oriented one-way B->A mapping with feasibility and unit-check enforcement."},
    {"v2_decode_frontier", gf_v2::py_v2_decode_frontier, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-2/3 cavity-guided pure-mass Frontier DP."},
    {"v2_decode_single", gf_v2::py_v2_decode_single, METH_VARARGS, "Run single-sweep diagnostic cavity-guided Frontier DP (for exactness/unit tests)."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef kGuidedModule = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "C++17 implementation of Guided Frontier and one-way sector conditioning.",
    -1,
    kGuidedMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // namespace

PyMODINIT_FUNC PyInit__native(void) {
    // Modified 2026-12-17. The runner checks its build before allocating a large model.
    PyObject* mod = PyModule_Create(&kGuidedModule);
    if (mod && PyModule_AddIntConstant(mod, "compact_limbs", kCompactLimbs) < 0) {
        Py_DECREF(mod);
        return nullptr;
    }
    return mod;
}
