// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Modified 2026-12-24 for QEDO. This translation unit registers the private
// audit module. Model setup and conditional BP share the helpers included below.
// The active frontier sweep and passive path tags live in guided_v2_core.hpp;
// the sweep for mutually exclusive outcomes lives in exclusive_frontier.hpp.
#include "_correlated_xz_frontier_native.cpp"

#include "puremass_v3_core.hpp"
#include "guided_v2_core.hpp"
#include "exclusive_frontier.hpp"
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

// Per-engine scratch storage for the helper BP bindings.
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

// Eight-lane relay BP for the helper posterior calculation.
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

// Python bindings

CoupledEngine* parse_coupled_engine_v3(PyObject* cap) {
    void* raw = PyCapsule_GetPointer(cap, "corr_coupled_bp_engine");
    if (!raw) throw std::runtime_error("invalid CoupledEngine capsule");
    return static_cast<CoupledEngine*>(raw);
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

PyMethodDef kGuidedMethods[] = {
    {"make_guided_model", py_make_guided_model, METH_VARARGS, "Create a dense guided model handle."},
    {"make_coupled_bp_engine", py_make_coupled_bp_engine_v3, METH_VARARGS, "Create CoupledEngine handle with workspace cleanup."},
    {"helper_bp_posteriors_native", py_helper_bp_posteriors_native, METH_VARARGS, "Thread-safe C++ helper-sector s_B sum-product BP posterior extractor."},
    {"screen_target_bp_native", py_screen_target_bp_native, METH_VARARGS, "Thread-safe C++ fast target-sector BP pre-screen on (D_A, priors_A, s_A)."},
    {"v2_make_e2w_engine", gf_v2::py_v2_make_e2w_engine, METH_VARARGS, "Create standalone Guided-Frontier v2.0.1 SimpleE2WEngine handle."},
    {"v2_make_kikuchi_plan", gf_v2::py_v2_make_kikuchi_plan, METH_VARARGS, "Create block-structured KikuchiPlan handle for Guided-Frontier v2.0.1."},
    {"v2_make_kikuchi_remap", gf_v2::py_v2_make_kikuchi_remap, METH_VARARGS, "Create cavity remap between two KikuchiPlan orientations."},
    {"v2_stage0_screen", gf_v2::py_v2_stage0_screen, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-0 D_B->D_A NMS pre-screen."},
    {"v2_condition", gf_v2::py_v2_condition, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-1 E2W/1W/marginal conditioning."},
    {"v2_check_helper_constraints", gf_v2::py_v2_check_helper_constraints, METH_VARARGS, "Thread-safe exact GF(2) helper feasibility and hard-target-constraint check."},
    {"v2_map_one_way_oriented", gf_v2::py_v2_map_one_way_oriented, METH_VARARGS, "Thread-safe exact oriented one-way B->A mapping with feasibility and unit-check enforcement."},
    {"v2_decode_frontier", gf_v2::py_v2_decode_frontier, METH_VARARGS, "Run Guided-Frontier v2.0.1 Stage-2/3 cavity-guided pure-mass Frontier DP."},
    {"exclusive_trace", exclusive::py_exclusive_trace, METH_VARARGS, "Audit sweep or region ranking for groups of mutually exclusive outcomes."},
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
