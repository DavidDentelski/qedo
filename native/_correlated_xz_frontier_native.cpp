// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Isolated private extension for Correlated X/Z Guided Frontier Decoding:
// 1. Dynamic per-shot physical prior + guided suffix/prefix updater (`decode_corr_guided`)
//    with exact 0-ULP parity against fresh DualGuidedModel construction.
// 2. Backtracked Viterbi Frontier solver (`decode_viterbi_toggles`) for resolving
//    non-converged opposite-sector syndromes (`D_B e_B = s_B`) with exact support recovery.
// 3. Coupled two-way / one-way extrinsic Bayesian + BP engine (`CorrCoupledBP`) running
//    entirely in C++ with zero GIL, zero per-shot heap allocations, and zero Python array hazards.
// Leaves _frontier_fast_native.cpp, _nonsuppressive_guided_native.cpp,
// _dual_weight_guided_native.cpp, and bp_disentangle_trajectory.cpp completely untouched.
#define PyInit__dual_weight_guided_native PyInit__dual_weight_guided_native_hidden
#include "_dual_weight_guided_native.cpp"
#undef PyInit__dual_weight_guided_native

#include <unordered_map>

namespace {

// ============================================================================
// Buffer Parsing Helper (Zero-Copy Fast Path for Contiguous float64 / uint8)
// ============================================================================

struct DoubleSpanOwner {
    Py_buffer buf{};
    bool has_buf = false;
    std::vector<double> fallback;
    const double* ptr = nullptr;
    std::size_t size = 0;

    DoubleSpanOwner() = default;
    DoubleSpanOwner(const DoubleSpanOwner&) = delete;
    DoubleSpanOwner& operator=(const DoubleSpanOwner&) = delete;

    ~DoubleSpanOwner() {
        if (has_buf) PyBuffer_Release(&buf);
    }

    void parse(PyObject* obj, const char* label, bool allow_zero = false) {
        if (PyObject_GetBuffer(obj, &buf, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
            if (buf.ndim == 1 && buf.itemsize == sizeof(double) && buf.format != nullptr && std::strcmp(buf.format, "d") == 0) {
                has_buf = true;
                ptr = static_cast<const double*>(buf.buf);
                size = static_cast<std::size_t>(buf.shape[0]);
                for (std::size_t i = 0; i < size; ++i) {
                    const bool lo_bad = allow_zero ? (ptr[i] < 0.0) : (ptr[i] <= 0.0);
                    if (!std::isfinite(ptr[i]) || lo_bad || ptr[i] >= 1.0) {
                        throw std::runtime_error(
                            std::string(label) + (allow_zero ? " entries must be finite and in [0, 1)" : " entries must be finite and strictly in (0, 1)")
                        );
                    }
                }
                return;
            }
            PyBuffer_Release(&buf);
            buf = Py_buffer{};
        }
        PyErr_Clear();
        PyObject* seq = PySequence_Fast(obj, label);
        if (!seq) throw std::runtime_error(std::string(label) + " must be a 1D float64 buffer or sequence");
        const auto n = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq));
        fallback.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, static_cast<Py_ssize_t>(i)));
            const bool lo_bad = allow_zero ? (v < 0.0) : (v <= 0.0);
            if (PyErr_Occurred() || !std::isfinite(v) || lo_bad || v >= 1.0) {
                Py_DECREF(seq);
                throw std::runtime_error(
                    std::string(label) + (allow_zero ? " entries must be finite and in [0, 1)" : " entries must be finite and strictly in (0, 1)")
                );
            }
            fallback[i] = v;
        }
        Py_DECREF(seq);
        ptr = fallback.data();
        size = n;
    }
};

struct ByteSpanOwner {
    Py_buffer buf{};
    bool has_buf = false;
    std::vector<unsigned char> fallback;
    const unsigned char* ptr = nullptr;
    std::size_t size = 0;

    ByteSpanOwner() = default;
    ByteSpanOwner(const ByteSpanOwner&) = delete;
    ByteSpanOwner& operator=(const ByteSpanOwner&) = delete;

    ~ByteSpanOwner() {
        if (has_buf) PyBuffer_Release(&buf);
    }

    void parse(PyObject* obj, std::size_t expected_len, const char* label) {
        if (PyObject_GetBuffer(obj, &buf, PyBUF_ND | PyBUF_C_CONTIGUOUS) == 0) {
            if (buf.ndim == 1 && buf.itemsize == 1 && static_cast<std::size_t>(buf.shape[0]) == expected_len) {
                has_buf = true;
                ptr = static_cast<const unsigned char*>(buf.buf);
                size = expected_len;
                return;
            }
            PyBuffer_Release(&buf);
            buf = Py_buffer{};
        }
        PyErr_Clear();
        PyObject* seq = PySequence_Fast(obj, label);
        if (!seq) throw std::runtime_error(std::string(label) + " must be a 1D uint8 buffer or sequence");
        const auto n = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq));
        if (n != expected_len) {
            Py_DECREF(seq);
            throw std::runtime_error(std::string(label) + " has unexpected length");
        }
        fallback.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const long v = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, static_cast<Py_ssize_t>(i)));
            if (PyErr_Occurred()) {
                Py_DECREF(seq);
                throw std::runtime_error(std::string(label) + " contains invalid integer");
            }
            fallback[i] = static_cast<unsigned char>(v & 1);
        }
        Py_DECREF(seq);
        ptr = fallback.data();
        size = n;
    }
};

// ============================================================================
// Single-Pass 0-ULP Dynamic Physical + Guided Updater + Lazy Pattern Evaluator
// ============================================================================

struct FastHandleAux {
    const NativeModel* model_ptr = nullptr;
    const Column* cols_ptr = nullptr;
    std::size_t n_cols = 0;
    std::uint64_t model_sig = 0;
    int n_dets = 0;
    std::vector<double> row_parity;
    std::vector<double> row_d;
    std::vector<std::uint8_t> row_rp_dirty;
    std::vector<std::uint32_t> before_offsets;
    std::vector<std::uint32_t> before_rows;
    std::vector<std::uint32_t> after_offsets;
    std::vector<std::uint32_t> after_rows;
    std::vector<std::int16_t> pat_before_idx;
    std::vector<std::int16_t> pat_after_idx;
    std::vector<std::uint8_t> pattern_fresh;

    static std::uint64_t compute_sig(const NativeModel& model) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        auto mix = [&](std::uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        const std::size_t nc = model.columns.size();
        mix(nc);
        mix(static_cast<std::uint64_t>(model.num_detectors));
        if (nc > 0) {
            const std::size_t idxs[3] = {0U, nc / 2U, nc - 1U};
            for (std::size_t idx : idxs) {
                const Column& c = model.columns[idx];
                mix(static_cast<std::uint64_t>(c.original_column_index));
                mix(static_cast<std::uint64_t>(c.before_terms.size()));
                mix(static_cast<std::uint64_t>(c.after_terms.size()));
                mix(reinterpret_cast<std::uintptr_t>(c.before_terms.data()));
                mix(reinterpret_cast<std::uintptr_t>(c.after_terms.data()));
            }
        }
        return h;
    }

    void init(const NativeModel& model) {
        model_ptr = &model;
        cols_ptr = model.columns.empty() ? nullptr : model.columns.data();
        n_cols = model.columns.size();
        model_sig = compute_sig(model);
        n_dets = model.num_detectors;
        row_parity.assign(static_cast<std::size_t>(std::max(1, n_dets)), 0.0);
        row_d.assign(static_cast<std::size_t>(std::max(1, n_dets)), 1.0);
        row_rp_dirty.assign(static_cast<std::size_t>(std::max(1, n_dets)), 0U);
        pattern_fresh.assign(n_cols, 1);

        before_offsets.assign(n_cols + 1, 0U);
        after_offsets.assign(n_cols + 1, 0U);
        for (std::size_t i = 0; i < n_cols; ++i) {
            before_offsets[i + 1] = before_offsets[i] + static_cast<std::uint32_t>(model.columns[i].before_terms.size());
            after_offsets[i + 1] = after_offsets[i] + static_cast<std::uint32_t>(model.columns[i].after_terms.size());
        }
        before_rows.resize(before_offsets[n_cols]);
        after_rows.resize(after_offsets[n_cols]);
        pat_before_idx.assign(n_cols * 12U, static_cast<std::int16_t>(-1));
        pat_after_idx.assign(n_cols * 12U, static_cast<std::int16_t>(-1));

        for (std::size_t i = 0; i < n_cols; ++i) {
            const Column& col = model.columns[i];
            const std::uint32_t bo = before_offsets[i];
            for (std::size_t t = 0; t < col.before_terms.size(); ++t) {
                const RowTerm& term = col.before_terms[t];
                before_rows[bo + static_cast<std::uint32_t>(t)] =
                    static_cast<std::uint32_t>(term.limb * 64 + __builtin_ctzll(term.bit));
            }
            const std::uint32_t ao = after_offsets[i];
            for (std::size_t t = 0; t < col.after_terms.size(); ++t) {
                const RowTerm& term = col.after_terms[t];
                after_rows[ao + static_cast<std::uint32_t>(t)] =
                    static_cast<std::uint32_t>(term.limb * 64 + __builtin_ctzll(term.bit));
            }
            if (col.pattern_table.enabled) {
                for (int r = 0; r < col.pattern_table.row_count; ++r) {
                    const auto& prow = col.pattern_table.rows[static_cast<std::size_t>(r)];
                    int b_match = -1, b_cnt = 0;
                    for (std::size_t t = 0; t < col.before_terms.size(); ++t) {
                        if (col.before_terms[t].limb == prow.limb && col.before_terms[t].bit == prow.bit) {
                            b_match = static_cast<int>(t);
                            ++b_cnt;
                        }
                    }
                    pat_before_idx[i * 12U + static_cast<std::size_t>(r)] =
                        static_cast<std::int16_t>(b_cnt == 0 ? -1 : (b_cnt == 1 && b_match <= 32760 ? b_match : -2));

                    int a_match = -1, a_cnt = 0;
                    for (std::size_t t = 0; t < col.after_terms.size(); ++t) {
                        if (col.after_terms[t].limb == prow.limb && col.after_terms[t].bit == prow.bit) {
                            a_match = static_cast<int>(t);
                            ++a_cnt;
                        }
                    }
                    pat_after_idx[i * 12U + static_cast<std::size_t>(r)] =
                        static_cast<std::int16_t>(a_cnt == 0 ? -1 : (a_cnt == 1 && a_match <= 32760 ? a_match : -2));
                }
            }
        }
    }
};

std::mutex g_aux_mutex;
std::unordered_map<DualGuidedModel*, std::unique_ptr<FastHandleAux>> g_aux_map;

FastHandleAux& get_or_init_aux(DualGuidedModel& handle) {
    const NativeModel& model = *handle.model;
    const Column* cptr = model.columns.empty() ? nullptr : model.columns.data();
    const std::uint64_t sig = FastHandleAux::compute_sig(model);
    std::lock_guard<std::mutex> lk(g_aux_mutex);
    auto& up = g_aux_map[&handle];
    if (!up || up->model_ptr != &model || up->cols_ptr != cptr || up->n_cols != model.columns.size() || up->model_sig != sig) {
        up = std::make_unique<FastHandleAux>();
        up->init(model);
    }
    return *up;
}

void corr_guided_destructor(PyObject* capsule) {
    void* raw = PyCapsule_GetPointer(capsule, "dw_guided_dense_model");
    if (raw != nullptr) {
        auto* h = static_cast<DualGuidedModel*>(raw);
        {
            std::lock_guard<std::mutex> lk(g_aux_mutex);
            g_aux_map.erase(h);
        }
        delete h;
    } else {
        PyErr_Clear();
    }
}

PyObject* py_make_corr_guided_model(PyObject* self, PyObject* args) {
    PyObject* cap = py_make_guided_model(self, args);
    if (!cap) return nullptr;
    if (PyCapsule_SetDestructor(cap, corr_guided_destructor) != 0) {
        Py_DECREF(cap);
        return nullptr;
    }
    return cap;
}

inline void extract_pattern_ba_fast(
    const Column& column,
    const FastHandleAux& aux,
    std::size_t col_idx,
    std::array<double, 12>& before,
    std::array<double, 12>& after
) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto& table = column.pattern_table;
    const std::int16_t* pb = aux.pat_before_idx.data() + col_idx * 12U;
    const std::int16_t* pa = aux.pat_after_idx.data() + col_idx * 12U;
    for (int r = 0; r < table.row_count; ++r) {
        const int bi = pb[r];
        if (bi >= 0) {
            before[static_cast<std::size_t>(r)] = column.before_terms[static_cast<std::size_t>(bi)].parity;
        } else if (bi == -1) {
            before[static_cast<std::size_t>(r)] = 0.0;
        } else {
            double acc = 0.0;
            const auto& row = table.rows[static_cast<std::size_t>(r)];
            for (const auto& term : column.before_terms) {
                if (term.limb == row.limb && term.bit == row.bit) acc += term.parity;
            }
            before[static_cast<std::size_t>(r)] = acc;
        }

        const int ai = pa[r];
        if (ai >= 0) {
            after[static_cast<std::size_t>(r)] = column.after_terms[static_cast<std::size_t>(ai)].parity;
        } else if (ai == -1) {
            after[static_cast<std::size_t>(r)] = 0.0;
        } else {
            double acc = 0.0;
            const auto& row = table.rows[static_cast<std::size_t>(r)];
            for (const auto& term : column.after_terms) {
                if (term.limb == row.limb && term.bit == row.bit) acc += term.parity;
            }
            after[static_cast<std::size_t>(r)] = acc;
        }
    }
}

inline void refresh_patterns_float_from_ba(
    Column& column,
    const std::array<double, 12>& before,
    const std::array<double, 12>& after
) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& table = column.pattern_table;
    if (!table.enabled) return;
    double* no = table.small_enabled ? table.no_delta_small.data() : table.no_delta.data();
    double* toggle = table.small_enabled ? table.toggle_delta_small.data() : table.toggle_delta.data();
    no[0] = 0.0;
    toggle[0] = 0.0;
    for (int row = 0; row < table.row_count; ++row) {
        const std::size_t prefix_count = std::size_t{1} << row;
        const double b_val = before[static_cast<std::size_t>(row)];
        const double a_val = after[static_cast<std::size_t>(row)];
        for (std::size_t prefix = 0; prefix < prefix_count; ++prefix) {
            no[prefix + prefix_count] = (no[prefix] - b_val) + a_val;
            toggle[prefix + prefix_count] = toggle[prefix] - b_val;
            toggle[prefix] += a_val;
        }
    }
}

void update_corr_dense(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    const double* phys_probs,
    std::size_t n_phys,
    const double* guide_probs,
    std::size_t n_guide,
    double gamma,
    bool eager_patterns
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *handle.model;
    for (const auto& column : model.columns) {
        const auto orig = static_cast<std::size_t>(column.original_column_index);
        if (column.original_column_index < 0 || orig >= n_phys || orig >= n_guide) {
            throw std::runtime_error("phys_probs / guide_probs length does not cover original_column_index");
        }
    }
    std::fill(handle.even.begin(), handle.even.end(), 1.0);
    std::fill(handle.odd.begin(), handle.odd.end(), 0.0);
    const double tiny = std::numeric_limits<double>::min();
    const double init_parity = std::log(tiny) - std::log(1.0);
    std::fill(aux.row_parity.begin(), aux.row_parity.end(), init_parity);
    std::fill(aux.pattern_fresh.begin(), aux.pattern_fresh.end(), eager_patterns ? std::uint8_t{1} : std::uint8_t{0});

    double* rp = aux.row_parity.data();
    const std::uint32_t* b_offs = aux.before_offsets.data();
    const std::uint32_t* b_rows = aux.before_rows.data();
    const std::uint32_t* a_offs = aux.after_offsets.data();
    const std::uint32_t* a_rows = aux.after_rows.data();

    for (std::size_t reverse = model.columns.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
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
        const double no_c = std::log1p(-p_phys);
        const double tog_lo = std::log(p_phys) - no_c;
        column.no_error_log_const = no_c;
        column.toggle_logodds = tog_lo;
        handle.base_guide_no_error_log_const[index] = no_c;
        handle.base_guide_toggle_logodds[index] = tog_lo;

        const double q = guide_probs[orig];
        compute_guided_column_weights(
            no_c,
            tog_lo,
            q,
            gamma,
            handle.guide_no_error_log_const[index],
            handle.guide_toggle_logodds[index]
        );
        for (int row : model.overlap_column_rows[index]) {
            const double e = handle.even[row];
            const double o = handle.odd[row];
            const double ne = (1.0 - q) * e + q * o;
            const double no_v = (1.0 - q) * o + q * e;
            handle.even[row] = ne;
            handle.odd[row] = no_v;
            rp[row] = std::log(std::max(no_v, tiny)) - std::log(std::max(ne, tiny));
        }
        {
            RowTerm* bterms = column.before_terms.data();
            const std::uint32_t bo = b_offs[index];
            const std::size_t nb = column.before_terms.size();
            for (std::size_t t = 0; t < nb; ++t) {
                bterms[t].parity = rp[b_rows[bo + static_cast<std::uint32_t>(t)]];
            }
        }
        if ((eager_patterns || (!model.force_full_key && model.n_limbs <= kCompactLimbs)
             || model.has_completion_constraints || model.force_full_key || !model.active4_supported)
            && column.pattern_table.enabled) {
            std::array<double, 12> b_arr{}, a_arr{};
            extract_pattern_ba_fast(column, aux, index, b_arr, a_arr);
            refresh_patterns_float_from_ba(column, b_arr, a_arr);
            aux.pattern_fresh[index] = 1U;
        }
    }
}

void ensure_all_patterns_fresh(DualGuidedModel& handle, FastHandleAux& aux) noexcept {
    auto& model = *handle.model;
    for (std::size_t index = 0; index < model.columns.size(); ++index) {
        auto& column = model.columns[index];
        if (column.pattern_table.enabled && !aux.pattern_fresh[index]) {
            std::array<double, 12> b_arr{}, a_arr{};
            extract_pattern_ba_fast(column, aux, index, b_arr, a_arr);
            refresh_patterns_float_from_ba(column, b_arr, a_arr);
            aux.pattern_fresh[index] = 1U;
        }
    }
}

void update_corr_precomputed(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    const double* no_c_arr,
    const double* tog_lo_arr,
    const double* g_no_c_arr,
    const double* g_tog_lo_arr,
    const double* guide_probs
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *handle.model;
    const bool need_eager_patterns = (!model.force_full_key && model.n_limbs <= kCompactLimbs)
        || model.has_completion_constraints || model.force_full_key || !model.active4_supported;
    std::fill(handle.even.begin(), handle.even.end(), 1.0);
    std::fill(handle.odd.begin(), handle.odd.end(), 0.0);
    const double tiny = std::numeric_limits<double>::min();
    const double init_parity = std::log(tiny) - std::log(1.0);
    std::fill(aux.row_parity.begin(), aux.row_parity.end(), init_parity);
    std::fill(aux.pattern_fresh.begin(), aux.pattern_fresh.end(), std::uint8_t{0});

    double* rp = aux.row_parity.data();
    const std::uint32_t* b_offs = aux.before_offsets.data();
    const std::uint32_t* b_rows = aux.before_rows.data();
    const std::uint32_t* a_offs = aux.after_offsets.data();
    const std::uint32_t* a_rows = aux.after_rows.data();

    for (std::size_t reverse = model.columns.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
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
        const double no_c = no_c_arr[orig];
        const double tog_lo = tog_lo_arr[orig];
        column.no_error_log_const = no_c;
        column.toggle_logodds = tog_lo;
        handle.base_guide_no_error_log_const[index] = no_c;
        handle.base_guide_toggle_logodds[index] = tog_lo;
        handle.guide_no_error_log_const[index] = g_no_c_arr[orig];
        handle.guide_toggle_logodds[index] = g_tog_lo_arr[orig];

        const double q = guide_probs[orig];
        for (int row : model.overlap_column_rows[index]) {
            const double e = handle.even[row];
            const double o = handle.odd[row];
            const double ne = (1.0 - q) * e + q * o;
            const double no_v = (1.0 - q) * o + q * e;
            handle.even[row] = ne;
            handle.odd[row] = no_v;
            rp[row] = std::log(std::max(no_v, tiny)) - std::log(std::max(ne, tiny));
        }
        {
            RowTerm* bterms = column.before_terms.data();
            const std::uint32_t bo = b_offs[index];
            const std::size_t nb = column.before_terms.size();
            for (std::size_t t = 0; t < nb; ++t) {
                bterms[t].parity = rp[b_rows[bo + static_cast<std::uint32_t>(t)]];
            }
        }
        if (need_eager_patterns && column.pattern_table.enabled) {
            std::array<double, 12> b_arr{}, a_arr{};
            extract_pattern_ba_fast(column, aux, index, b_arr, a_arr);
            refresh_patterns_float_from_ba(column, b_arr, a_arr);
            aux.pattern_fresh[index] = 1U;
        }
    }
}

inline double fast_log_pos_inline(double x) noexcept {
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
    const double poly = 1.0 + z2 * (0.3333333333333333 + z2 * (0.2 + z2 * (0.14285714285714285 + z2 * 0.1111111111111111)));
    return static_cast<double>(e_adj) * 0.6931471805599453 + 2.0 * z * poly;
}

inline double fast_log_odd_over_even(double d) noexcept {
    constexpr double tiny = std::numeric_limits<double>::min();
    const double o_v = std::max(0.5 * (1.0 - d), tiny);
    const double e_v = std::max(0.5 * (1.0 + d), tiny);
    return fast_log_pos_inline(o_v / e_v);
}

void update_corr_fast_precomputed(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    const double* no_c_arr,
    const double* tog_lo_arr,
    const double* g_no_c_arr,
    const double* g_tog_lo_arr,
    const double* guide_probs
) noexcept {
    auto& model = *handle.model;
    const bool need_eager_patterns = (!model.force_full_key && model.n_limbs <= kCompactLimbs)
        || model.has_completion_constraints || model.force_full_key || !model.active4_supported;
    const double init_parity = -708.3964185322641; // std::log(DBL_MIN)
    std::fill(aux.row_parity.begin(), aux.row_parity.end(), init_parity);
    std::fill(aux.row_d.begin(), aux.row_d.end(), 1.0);
    std::fill(aux.row_rp_dirty.begin(), aux.row_rp_dirty.end(), std::uint8_t{0});
    std::fill(aux.pattern_fresh.begin(), aux.pattern_fresh.end(), std::uint8_t{0});

    double* rp = aux.row_parity.data();
    double* rd = aux.row_d.data();
    std::uint8_t* dirty = aux.row_rp_dirty.data();
    const std::uint32_t* b_offs = aux.before_offsets.data();
    const std::uint32_t* b_rows = aux.before_rows.data();
    const std::uint32_t* a_offs = aux.after_offsets.data();
    const std::uint32_t* a_rows = aux.after_rows.data();

    for (std::size_t reverse = model.columns.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
        auto& column = model.columns[index];
        {
            RowTerm* aterms = column.after_terms.data();
            const std::uint32_t ao = a_offs[index];
            const std::size_t na = column.after_terms.size();
            for (std::size_t t = 0; t < na; ++t) {
                const std::uint32_t r = a_rows[ao + static_cast<std::uint32_t>(t)];
                if (dirty[r]) {
                    rp[r] = fast_log_odd_over_even(rd[r]);
                    dirty[r] = 0U;
                }
                aterms[t].parity = rp[r];
            }
        }

        const auto orig = static_cast<std::size_t>(column.original_column_index);
        const double no_c = no_c_arr[orig];
        const double tog_lo = tog_lo_arr[orig];
        column.no_error_log_const = no_c;
        column.toggle_logodds = tog_lo;
        handle.base_guide_no_error_log_const[index] = no_c;
        handle.base_guide_toggle_logodds[index] = tog_lo;
        handle.guide_no_error_log_const[index] = g_no_c_arr[orig];
        handle.guide_toggle_logodds[index] = g_tog_lo_arr[orig];

        const double one_m_2q = 1.0 - 2.0 * guide_probs[orig];
        for (int row : model.overlap_column_rows[index]) {
            rd[row] *= one_m_2q;
            dirty[row] = 1U;
        }
        {
            RowTerm* bterms = column.before_terms.data();
            const std::uint32_t bo = b_offs[index];
            const std::size_t nb = column.before_terms.size();
            for (std::size_t t = 0; t < nb; ++t) {
                const std::uint32_t r = b_rows[bo + static_cast<std::uint32_t>(t)];
                if (dirty[r]) {
                    rp[r] = fast_log_odd_over_even(rd[r]);
                    dirty[r] = 0U;
                }
                bterms[t].parity = rp[r];
            }
        }
        if (need_eager_patterns && column.pattern_table.enabled) {
            std::array<double, 12> b_arr{}, a_arr{};
            extract_pattern_ba_fast(column, aux, index, b_arr, a_arr);
            refresh_patterns_float_from_ba(column, b_arr, a_arr);
            aux.pattern_fresh[index] = 1U;
        }
    }
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs, bool MaxGuideMerge = false>
DecodeResult decode_corr_active4_lazy_impl(
    NativeModel& model,
    FastHandleAux& aux,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    DualCompact4WorkspaceT<LogicalLimbs, DetectorLimbs>& workspace
) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using Key4 = Key4T<LogicalLimbs, DetectorLimbs>;
    using BaseState4 = State4T<LogicalLimbs, DetectorLimbs>;
    using DualState4Local = DualState4T<LogicalLimbs, DetectorLimbs>;
    using DualCandidate4Local = DualCandidate4T<LogicalLimbs, DetectorLimbs>;
    using CandidateBetter = DualActive4CandidateBetterT<LogicalLimbs, DetectorLimbs>;

    const double total_started = now_seconds();
    DecodeResult result;
    result.stats.no_path_count = 0;

    auto& states = workspace.states;
    auto& merged = workspace.merged;
    auto& survivor_indices = workspace.survivor_indices;
    auto& merge_bucket_indices = workspace.merge_bucket_indices;
    auto& merge_bucket_generations = workspace.merge_bucket_generations;
    auto& merge_generation = workspace.merge_generation;

    const bool disable_one_pass_prune = one_pass_prune_disabled();
    const std::size_t one_pass_prune_min = one_pass_prune_min_candidates();
    const bool disable_final_prune_sort = final_prune_sort_disabled();
    const bool disable_close_empty_split_merge = close_empty_split_merge_disabled();
    const bool disable_no_merge_transition = no_merge_transition_disabled();
    const bool disable_single_parent_step = single_parent_step_disabled();
    const bool use_single_parent_step =
        !disable_single_parent_step
        && !model.force_full_key
        && !model.has_completion_constraints
        && model.n_limbs > kCompactLimbs
        && model.active4_supported;
    const bool profile_enabled = native_profile_enabled();
    const bool enable_pair = std::getenv("FRONTIERFAST_NATIVE_DISABLE_PAIR_LAZY") == nullptr;
    const char* pair_min_raw = std::getenv("FRONTIERFAST_NATIVE_PAIR_MIN_STATES");
    const std::size_t pair_min = pair_min_raw ? std::strtoul(pair_min_raw, nullptr, 10) : 64;
    const std::size_t lazy_table_threshold = std::min<std::size_t>(16, pair_min);

    states.clear();
    states.push_back(DualState4Local{BaseState4{Key4{}, 0.0, 0.0}, 0.0});

    for (std::size_t column_index = 0; column_index < model.columns.size(); ++column_index) {
        Column& column = model.columns[column_index];
        const double p_no_const = column.no_error_log_const;
        const double p_tog_lo = column.toggle_logodds;
        const double g_no_const = guide_no_error_log_const[column_index];
        const double g_tog_lo = guide_toggle_logodds[column_index];

        bool use_direct_ba_eval = false;
        bool ba_ready = false;
        std::array<double, 12> b_arr{}, a_arr{};
        std::size_t prepared_syndrome_pattern = std::numeric_limits<std::size_t>::max();

        if (column.pattern_table.enabled) {
            if (!aux.pattern_fresh[column_index]) {
                if (states.size() >= lazy_table_threshold) {
                    extract_pattern_ba_fast(column, aux, column_index, b_arr, a_arr);
                    refresh_patterns_float_from_ba(column, b_arr, a_arr);
                    aux.pattern_fresh[column_index] = 1;
                } else {
                    use_direct_ba_eval = true;
                }
            }
            if (!use_direct_ba_eval && states.size() >= 8) {
                prepared_syndrome_pattern = 0;
                for (std::size_t i = 0; i < static_cast<std::size_t>(column.pattern_table.row_count); ++i) {
                    const RowTerm& term = column.pattern_table.rows[i];
                    if (syndrome[static_cast<std::size_t>(term.limb)] & term.bit) {
                        prepared_syndrome_pattern |= std::size_t{1} << i;
                    }
                }
            }
        }

        auto eval_parities = [&](const DualState4Local& parent) -> std::pair<double, double> {
            if (__builtin_expect(!use_direct_ba_eval, 1)) {
                return child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
            }
            if (!ba_ready) {
                extract_pattern_ba_fast(column, aux, column_index, b_arr, a_arr);
                ba_ready = true;
            }
            const std::size_t pattern = local_pattern_index_active4(parent, syndrome, column.pattern_table);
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
            return {parent.parity_logodds + no_d, parent.parity_logodds + tog_d};
        };

        result.stats.processed_columns = static_cast<int>(column_index) + 1;

        if (enable_pair && states.size() >= pair_min && !model.has_completion_constraints
            && disable_close_empty_split_merge && column.close_nonzero_count == 0
            && column.active4_no_child_identity && column.no_child_injective4
            && std::isfinite(p_tog_lo)
            && !(column.toggle_has_new_active_bit && !disable_no_merge_transition)) {
            if (!dual_active_pair_step<LogicalLimbs, DetectorLimbs, MaxGuideMerge>(
                    model, column, g_no_const, g_tog_lo, syndrome, K, Delta, score_alpha, score_mode,
                    disable_one_pass_prune, one_pass_prune_min, disable_final_prune_sort,
                    profile_enabled, prepared_syndrome_pattern, workspace, result)) {
                result.ok = false;
                result.stats.no_path_count = 1;
                result.stats.total_time_s = now_seconds() - total_started;
                return result;
            }
            continue;
        }

        merged.clear();
        merged.reserve(states.size() * 2);
        std::size_t merge_bucket_mask = 0;
        bool use_merge_index = false;

        auto emit_child = [&](const Key4& key, double phys_logmass, double guide_logmass, double parity_logodds) {
            if (profile_enabled) result.stats.profile_emit_child_calls += 1ULL;
            if (!use_merge_index) {
                for (DualCandidate4Local& existing : merged) {
                    if (active4_key_equal_after(existing.key, key, column, model.n_logical_limbs)) {
                        existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_logmass);
                        existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_logmass);
                        if (profile_enabled) result.stats.profile_merge_duplicate_count += 1ULL;
                        return;
                    }
                }
                if (merged.size() < kLinearMergeLimit) {
                    merged.push_back(DualCandidate4Local{
                        key, phys_logmass, guide_logmass, parity_logodds,
                        -std::numeric_limits<double>::infinity()
                    });
                    return;
                }
                const std::size_t bucket_count = merge_bucket_count_for(states.size() * 2 + 2);
                if (merge_bucket_indices.size() < bucket_count) {
                    merge_bucket_indices.resize(bucket_count, 0);
                    merge_bucket_generations.resize(bucket_count, 0);
                }
                merge_generation += 1U;
                if (merge_generation == 0) {
                    std::fill(merge_bucket_generations.begin(), merge_bucket_generations.end(), 0);
                    merge_generation = 1;
                }
                merge_bucket_mask = bucket_count - 1U;
                for (std::size_t index = 0; index < merged.size(); ++index) {
                    std::size_t slot =
                        active4_hash_after(merged[index].key, column, model.n_logical_limbs) & merge_bucket_mask;
                    while (merge_bucket_generations[slot] == merge_generation) {
                        slot = (slot + 1U) & merge_bucket_mask;
                    }
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                }
                use_merge_index = true;
            }
            std::size_t slot = active4_hash_after(key, column, model.n_logical_limbs) & merge_bucket_mask;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    const std::size_t index = merged.size();
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                    merged.push_back(DualCandidate4Local{
                        key, phys_logmass, guide_logmass, parity_logodds,
                        -std::numeric_limits<double>::infinity()
                    });
                    return;
                }
                const std::size_t existing_index = merge_bucket_indices[slot];
                DualCandidate4Local& existing = merged[existing_index];
                if (active4_key_equal_after(existing.key, key, column, model.n_logical_limbs)) {
                    existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_logmass);
                    existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_logmass);
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
            }
        };

        const double transition_started = model.collect_phase_timing ? now_seconds() : 0.0;
        const bool toggle_finite = std::isfinite(p_tog_lo);
        const bool close_empty = column.close_nonzero_count == 0;
        result.stats.transition_evals +=
            static_cast<std::uint64_t>(states.size()) * static_cast<std::uint64_t>(toggle_finite ? 2 : 1);

        if (use_single_parent_step && states.size() == 1 && score_mode == 0) {
            const DualState4Local parent = states[0];
            const auto closure_acceptance = closure_acceptance_active4(parent, column, syndrome, toggle_finite);
            const bool no_accepted = closure_acceptance.first;
            const bool toggle_accepted = closure_acceptance.second;
            DualCandidate4Local first_candidate;
            DualCandidate4Local second_candidate;
            bool have_first_candidate = false;
            bool have_second_candidate = false;
            auto add_direct_candidate = [&](const Key4& key, double phys_lm, double guide_lm, double parity_lo) {
                if (!have_first_candidate) {
                    first_candidate = DualCandidate4Local{
                        key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()
                    };
                    have_first_candidate = true;
                    return;
                }
                if (active4_key_equal_after(first_candidate.key, key, column, model.n_logical_limbs)) {
                    first_candidate.phys_logmass = logaddexp_pair(first_candidate.phys_logmass, phys_lm);
                    first_candidate.guide_logmass = combine_guide_logmass<MaxGuideMerge>(first_candidate.guide_logmass, guide_lm);
                    return;
                }
                second_candidate = DualCandidate4Local{
                    key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()
                };
                have_second_candidate = true;
            };

            if (no_accepted || toggle_accepted) {
                const auto parity_pair = eval_parities(parent);
                const double base_phys = parent.logmass + p_no_const;
                const double base_guide = parent.guide_logmass + g_no_const;
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                if (no_accepted) {
                    add_direct_candidate(no_key, base_phys, base_guide, parity_pair.first);
                }
                if (toggle_accepted) {
                    Key4 toggle_key = no_key;
                    toggle_key.logical = logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs);
                    apply_active_toggle_to_child_active4(toggle_key, column);
                    add_direct_candidate(
                        toggle_key,
                        base_phys + p_tog_lo,
                        base_guide + g_tog_lo,
                        parity_pair.second
                    );
                }
            }
            if (model.collect_phase_timing) {
                result.stats.transition_time_s += now_seconds() - transition_started;
            }
            const std::uint64_t candidate_count =
                static_cast<std::uint64_t>(have_first_candidate ? (have_second_candidate ? 2 : 1) : 0);
            result.stats.max_pre_prune_state_count = std::max(result.stats.max_pre_prune_state_count, candidate_count);
            result.stats.sum_pre_prune_state_count += candidate_count;
            if (candidate_count == 0) {
                result.stats.no_path_count = 1;
                result.stats.total_time_s = now_seconds() - total_started;
                result.ok = false;
                return result;
            }
            first_candidate.score = first_candidate.guide_logmass + score_alpha * first_candidate.parity_logodds;
            double best_score = first_candidate.score;
            if (have_second_candidate) {
                second_candidate.score = second_candidate.guide_logmass + score_alpha * second_candidate.parity_logodds;
                if (second_candidate.score > best_score) best_score = second_candidate.score;
            }
            const double cutoff = best_score - Delta;
            const bool keep_first = first_candidate.score >= cutoff;
            const bool keep_second = have_second_candidate && second_candidate.score >= cutoff;

            states.clear();
            CandidateBetter better{&column, model.n_logical_limbs};
            auto push_surv = [&](const DualCandidate4Local& s) {
                states.push_back(DualState4Local{BaseState4{s.key, s.phys_logmass, s.parity_logodds}, s.guide_logmass});
            };
            if (keep_first && keep_second && K == 1) {
                push_surv(better(second_candidate, first_candidate) ? second_candidate : first_candidate);
            } else if (keep_first && keep_second && !disable_final_prune_sort) {
                if (better(second_candidate, first_candidate)) {
                    push_surv(second_candidate);
                    push_surv(first_candidate);
                } else {
                    push_surv(first_candidate);
                    push_surv(second_candidate);
                }
            } else {
                if (keep_first) push_surv(first_candidate);
                if (keep_second) push_surv(second_candidate);
            }
            record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(states.size()));
            if (states.empty()) {
                result.stats.no_path_count = 1;
                result.stats.total_time_s = now_seconds() - total_started;
                result.ok = false;
                return result;
            }
            continue;
        }

        if (close_empty && toggle_finite && column.no_child_injective4 && column.toggle_has_new_active_bit
            && !disable_no_merge_transition) {
            merged.reserve(states.size() * 2);
            for (const DualState4Local& parent : states) {
                const auto parity_pair = eval_parities(parent);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                const double base_phys = parent.logmass + p_no_const;
                const double base_guide = parent.guide_logmass + g_no_const;
                merged.push_back(DualCandidate4Local{
                    no_key, base_phys, base_guide, parity_pair.first,
                    -std::numeric_limits<double>::infinity()
                });
                Key4 toggle_key = no_key;
                logical_xor_inplace(toggle_key.logical, column.toggle_logical, model.n_logical_limbs);
                apply_active_toggle_to_child_active4(toggle_key, column);
                merged.push_back(DualCandidate4Local{
                    toggle_key, base_phys + p_tog_lo, base_guide + g_tog_lo, parity_pair.second,
                    -std::numeric_limits<double>::infinity()
                });
            }
        } else if (close_empty && toggle_finite) {
            for (const DualState4Local& parent : states) {
                const auto parity_pair = eval_parities(parent);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                Key4 toggle_key = no_key;
                logical_xor_inplace(toggle_key.logical, column.toggle_logical, model.n_logical_limbs);
                apply_active_toggle_to_child_active4(toggle_key, column);
                const double base_phys = parent.logmass + p_no_const;
                const double base_guide = parent.guide_logmass + g_no_const;
                emit_child(no_key, base_phys, base_guide, parity_pair.first);
                emit_child(toggle_key, base_phys + p_tog_lo, base_guide + g_tog_lo, parity_pair.second);
            }
        } else if (close_empty) {
            for (const DualState4Local& parent : states) {
                const auto parity_pair = eval_parities(parent);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
            }
        } else {
            for (const DualState4Local& parent : states) {
                const auto closure_acceptance = closure_acceptance_active4(parent, column, syndrome, toggle_finite);
                const bool no_accepted = closure_acceptance.first;
                const bool toggle_accepted = closure_acceptance.second;
                if (!no_accepted && !toggle_accepted) continue;
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                const auto parity_pair = eval_parities(parent);
                if (no_accepted) {
                    emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
                }
                if (toggle_accepted) {
                    Key4 toggle_key = no_key;
                    toggle_key.logical = logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs);
                    apply_active_toggle_to_child_active4(toggle_key, column);
                    emit_child(
                        toggle_key,
                        parent.logmass + p_no_const + p_tog_lo,
                        parent.guide_logmass + g_no_const + g_tog_lo,
                        parity_pair.second
                    );
                }
            }
        }

        const std::uint64_t candidate_count = static_cast<std::uint64_t>(merged.size());
        result.stats.max_pre_prune_state_count = std::max(result.stats.max_pre_prune_state_count, candidate_count);
        result.stats.sum_pre_prune_state_count += candidate_count;
        if (merged.empty()) {
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            result.ok = false;
            return result;
        }

        CandidateBetter better{&column, model.n_logical_limbs};
        auto better_index = [&](std::size_t lhs, std::size_t rhs) { return better(merged[lhs], merged[rhs]); };
        prune_dual_candidates_generic(
            merged, K, Delta, score_alpha, score_mode,
            disable_one_pass_prune, one_pass_prune_min, disable_final_prune_sort,
            profile_enabled, survivor_indices, workspace.secondary_indices, workspace.kept_flags,
            result.stats, better_index
        );
        states.clear();
        states.reserve(survivor_indices.size());
        for (std::size_t survivor_index : survivor_indices) {
            const DualCandidate4Local& survivor = merged[survivor_index];
            states.push_back(DualState4Local{
                BaseState4{survivor.key, survivor.phys_logmass, survivor.parity_logodds},
                survivor.guide_logmass
            });
        }
        record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(states.size()));
        if (states.empty()) {
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            result.ok = false;
            return result;
        }
    }

    const Column empty_column;
    const Column& terminal_column = model.columns.empty() ? empty_column : model.columns.back();
    for (const DualState4Local& state : states) {
        bool nonzero = false;
        for (int slot = 0; slot < terminal_column.active_nonzero_count; ++slot) {
            if (state.key.det[static_cast<std::size_t>(slot)] != 0) {
                nonzero = true;
                break;
            }
        }
        if (nonzero) continue;
        LogicalMask logical{};
        std::copy(state.key.logical.begin(), state.key.logical.end(), logical.begin());
        auto found = result.terminal_log_masses.find(logical);
        if (found == result.terminal_log_masses.end()) {
            result.terminal_log_masses[logical] = state.logmass;
        } else {
            found->second = logaddexp_pair(found->second, state.logmass);
        }
    }

    if (result.terminal_log_masses.empty()) {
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
    for (const auto& item : result.terminal_log_masses) {
        const LogicalMask& logical = item.first;
        const double log_mass = item.second;
        result.log_evidence = logaddexp_pair(result.log_evidence, log_mass);
        if (!have_hat || log_mass > top1 || (log_mass == top1 && logical < result.logical_hat)) {
            top2 = top1;
            top1 = log_mass;
            result.logical_hat = logical;
            have_hat = true;
        } else if (log_mass > top2) {
            top2 = log_mass;
        }
    }
    result.terminal_top_log_mass_gap =
        std::isfinite(top2) ? (top1 - top2) : std::numeric_limits<double>::infinity();
    result.stats.no_path_count = 0;
    result.stats.total_time_s = now_seconds() - total_started;
    return result;
}

template <bool MaxGuideMerge>
DecodeResult dispatch_corr_dual_lazy_typed(
    NativeModel& model,
    FastHandleAux& aux,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    DualCompact4Workspace& compact_ws,
    DualFullWorkspace& full_ws
) {
    if (!model.force_full_key && model.n_limbs <= kCompactLimbs) {
        return decode_dual_compact4_with_workspace<MaxGuideMerge>(
            model, guide_no_error_log_const, guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, compact_ws
        );
    }
    if (model.has_completion_constraints || model.force_full_key || !model.active4_supported) {
        return decode_dual_full_with_workspace<MaxGuideMerge>(
            model, guide_no_error_log_const, guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, full_ws
        );
    }
    if (use_compact_logical_float_key(model)) {
        if (model.max_active_limbs <= 4 && !detector4_disabled()) {
            return decode_corr_active4_lazy_impl<1, 4, MaxGuideMerge>(
                model, aux, guide_no_error_log_const, guide_toggle_logodds,
                syndrome, K, Delta, score_alpha, score_mode, compact_ws.compact_detector4
            );
        }
        return decode_corr_active4_lazy_impl<1, kCompactLimbs, MaxGuideMerge>(
            model, aux, guide_no_error_log_const, guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, compact_ws.compact_logical
        );
    }
    return decode_corr_active4_lazy_impl<kMaxLogicalLimbs, kCompactLimbs, MaxGuideMerge>(
        model, aux, guide_no_error_log_const, guide_toggle_logodds,
        syndrome, K, Delta, score_alpha, score_mode, compact_ws
    );
}

DecodeResult decode_corr_dual_lazy(
    DualGuidedModel& handle,
    FastHandleAux& aux,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int guide_merge_mode,
    int score_mode
) {
    if (K <= 0) throw std::runtime_error("K must be positive");
    if (!std::isfinite(Delta) || Delta < 0.0) throw std::runtime_error("Delta must be finite and non-negative");
    if (!std::isfinite(score_alpha) || score_alpha < 0.0) throw std::runtime_error("score_alpha must be finite and non-negative");
    if (guide_merge_mode != 0 && guide_merge_mode != 1) throw std::runtime_error("guide_merge_mode must be 0 or 1");
    if (score_mode < 0 || score_mode > 2) throw std::runtime_error("score_mode must be 0, 1, or 2");
    if (guide_merge_mode == 1) {
        return dispatch_corr_dual_lazy_typed<true>(
            *handle.model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, handle.compact_ws, handle.full_ws
        );
    }
    return dispatch_corr_dual_lazy_typed<false>(
        *handle.model, aux, handle.guide_no_error_log_const, handle.guide_toggle_logodds,
        syndrome, K, Delta, score_alpha, score_mode, handle.compact_ws, handle.full_ws
    );
}

// ============================================================================
// Backtracked Viterbi Support Solver (for Rare Non-Converged Opposite-Sector s_B)
// ============================================================================

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
struct ViterbiCand4T {
    Key4T<LogicalLimbs, DetectorLimbs> key;
    double phys_logmass = -std::numeric_limits<double>::infinity();
    double guide_logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
    std::uint32_t parent_idx = 0;
    std::uint8_t toggled = 0;
};

struct ViterbiCand {
    Key key;
    double phys_logmass = -std::numeric_limits<double>::infinity();
    double guide_logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
    std::uint32_t parent_idx = 0;
    std::uint8_t toggled = 0;
};

struct ViterbiSupportResult {
    bool ok = false;
    double best_logmass = -std::numeric_limits<double>::infinity();
    std::vector<int> toggled_orig_cols;
    std::map<LogicalMask, std::pair<double, std::vector<int>>> coset_reps;
    double wall_s = 0.0;
};

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs>
ViterbiSupportResult decode_viterbi_active4_support_impl(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    bool collect_all_cosets = false
) {
    using Key4 = Key4T<LogicalLimbs, DetectorLimbs>;
    using BaseState4 = State4T<LogicalLimbs, DetectorLimbs>;
    using DualState4Local = DualState4T<LogicalLimbs, DetectorLimbs>;
    using VCand4 = ViterbiCand4T<LogicalLimbs, DetectorLimbs>;

    const double t0 = now_seconds();
    ViterbiSupportResult out;
    const std::size_t n_cols = model.columns.size();

    std::vector<DualState4Local> states;
    states.push_back(DualState4Local{BaseState4{Key4{}, 0.0, 0.0}, 0.0});
    std::vector<VCand4> merged;
    std::vector<std::size_t> survivor_indices;
    std::vector<std::size_t> merge_bucket_indices;
    std::vector<std::uint32_t> merge_bucket_generations;
    std::uint32_t merge_generation = 1;

    std::vector<std::vector<std::uint32_t>> step_parent(n_cols);
    std::vector<std::vector<std::uint8_t>> step_toggled(n_cols);

    for (std::size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
        const Column& column = model.columns[col_idx];
        const double p_no = column.no_error_log_const;
        const double p_tog = column.toggle_logodds;
        const double g_no = guide_no_error_log_const[col_idx];
        const double g_tog = guide_toggle_logodds[col_idx];

        std::size_t prepared_syndrome_pattern = std::numeric_limits<std::size_t>::max();
        if (column.pattern_table.enabled && states.size() >= 8) {
            prepared_syndrome_pattern = 0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(column.pattern_table.row_count); ++i) {
                const RowTerm& term = column.pattern_table.rows[i];
                if (syndrome[static_cast<std::size_t>(term.limb)] & term.bit) {
                    prepared_syndrome_pattern |= std::size_t{1} << i;
                }
            }
        }

        merged.clear();
        merged.reserve(states.size() * 2);
        std::size_t merge_bucket_mask = 0;
        bool use_merge_index = false;

        auto emit = [&](const Key4& key, double phys_lm, double guide_lm, double parity_lo, std::uint32_t p_idx, std::uint8_t tog) {
            if (!use_merge_index) {
                for (VCand4& ex : merged) {
                    if (active4_key_equal_after(ex.key, key, column, model.n_logical_limbs)) {
                        if (phys_lm > ex.phys_logmass) {
                            ex.phys_logmass = phys_lm;
                            ex.parent_idx = p_idx;
                            ex.toggled = tog;
                        }
                        if (guide_lm > ex.guide_logmass) ex.guide_logmass = guide_lm;
                        return;
                    }
                }
                if (merged.size() < kLinearMergeLimit) {
                    merged.push_back(VCand4{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity(), p_idx, tog});
                    return;
                }
                const std::size_t bucket_count = merge_bucket_count_for(states.size() * 2 + 2);
                if (merge_bucket_indices.size() < bucket_count) {
                    merge_bucket_indices.resize(bucket_count, 0);
                    merge_bucket_generations.resize(bucket_count, 0);
                }
                merge_generation += 1U;
                if (merge_generation == 0) {
                    std::fill(merge_bucket_generations.begin(), merge_bucket_generations.end(), 0);
                    merge_generation = 1;
                }
                merge_bucket_mask = bucket_count - 1U;
                for (std::size_t idx = 0; idx < merged.size(); ++idx) {
                    std::size_t slot = active4_hash_after(merged[idx].key, column, model.n_logical_limbs) & merge_bucket_mask;
                    while (merge_bucket_generations[slot] == merge_generation) slot = (slot + 1U) & merge_bucket_mask;
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = idx;
                }
                use_merge_index = true;
            }
            std::size_t slot = active4_hash_after(key, column, model.n_logical_limbs) & merge_bucket_mask;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    const std::size_t idx = merged.size();
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = idx;
                    merged.push_back(VCand4{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity(), p_idx, tog});
                    return;
                }
                VCand4& ex = merged[merge_bucket_indices[slot]];
                if (active4_key_equal_after(ex.key, key, column, model.n_logical_limbs)) {
                    if (phys_lm > ex.phys_logmass) {
                        ex.phys_logmass = phys_lm;
                        ex.parent_idx = p_idx;
                        ex.toggled = tog;
                    }
                    if (guide_lm > ex.guide_logmass) ex.guide_logmass = guide_lm;
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
            }
        };

        const bool toggle_finite = std::isfinite(p_tog);
        const bool close_empty = column.close_nonzero_count == 0;
        if (close_empty && toggle_finite && column.no_child_injective4 && column.toggle_has_new_active_bit) {
            for (std::size_t p_idx = 0; p_idx < states.size(); ++p_idx) {
                const DualState4Local& parent = states[p_idx];
                const auto pp = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                const double bp = parent.logmass + p_no;
                const double bg = parent.guide_logmass + g_no;
                merged.push_back(VCand4{no_key, bp, bg, pp.first, -std::numeric_limits<double>::infinity(), static_cast<std::uint32_t>(p_idx), 0});

                Key4 tog_key = no_key;
                logical_xor_inplace(tog_key.logical, column.toggle_logical, model.n_logical_limbs);
                apply_active_toggle_to_child_active4(tog_key, column);
                merged.push_back(VCand4{tog_key, bp + p_tog, bg + g_tog, pp.second, -std::numeric_limits<double>::infinity(), static_cast<std::uint32_t>(p_idx), 1});
            }
        } else {
            for (std::size_t p_idx = 0; p_idx < states.size(); ++p_idx) {
                const DualState4Local& parent = states[p_idx];
                const auto acc = close_empty
                    ? std::make_pair(true, toggle_finite)
                    : closure_acceptance_active4(parent, column, syndrome, toggle_finite);
                if (!acc.first && !acc.second) continue;
                const auto pp = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                if (acc.first) {
                    emit(no_key, parent.logmass + p_no, parent.guide_logmass + g_no, pp.first, static_cast<std::uint32_t>(p_idx), 0);
                }
                if (acc.second) {
                    Key4 tog_key = no_key;
                    tog_key.logical = logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs);
                    apply_active_toggle_to_child_active4(tog_key, column);
                    emit(tog_key, parent.logmass + p_no + p_tog, parent.guide_logmass + g_no + g_tog, pp.second, static_cast<std::uint32_t>(p_idx), 1);
                }
            }
        }

        if (merged.empty()) {
            out.wall_s = now_seconds() - t0;
            return out;
        }

        double best_score = -std::numeric_limits<double>::infinity();
        for (auto& c : merged) {
            c.score = c.guide_logmass + score_alpha * c.parity_logodds;
            if (c.score > best_score) best_score = c.score;
        }
        const double cutoff = best_score - Delta;
        survivor_indices.clear();
        survivor_indices.reserve(merged.size());
        for (std::size_t idx = 0; idx < merged.size(); ++idx) {
            if (merged[idx].score >= cutoff) survivor_indices.push_back(idx);
        }
        auto better_idx = [&](std::size_t a, std::size_t b) {
            const auto& lhs = merged[a];
            const auto& rhs = merged[b];
            if (lhs.score != rhs.score) return lhs.score > rhs.score;
            if (lhs.guide_logmass != rhs.guide_logmass) return lhs.guide_logmass > rhs.guide_logmass;
            if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
            return active4_key_less_after(lhs.key, rhs.key, column, model.n_logical_limbs);
        };
        if (static_cast<int>(survivor_indices.size()) > K) {
            std::nth_element(survivor_indices.begin(), survivor_indices.begin() + K, survivor_indices.end(), better_idx);
            survivor_indices.resize(static_cast<std::size_t>(K));
        }

        auto& sp = step_parent[col_idx];
        auto& st = step_toggled[col_idx];
        sp.resize(survivor_indices.size());
        st.resize(survivor_indices.size());
        states.clear();
        states.reserve(survivor_indices.size());
        for (std::size_t k = 0; k < survivor_indices.size(); ++k) {
            const auto& s = merged[survivor_indices[k]];
            sp[k] = s.parent_idx;
            st[k] = s.toggled;
            states.push_back(DualState4Local{BaseState4{s.key, s.phys_logmass, s.parity_logodds}, s.guide_logmass});
        }
    }

    const Column empty_col;
    const Column& term_col = model.columns.empty() ? empty_col : model.columns.back();
    std::size_t best_term_idx = static_cast<std::size_t>(-1);
    double best_lm = -std::numeric_limits<double>::infinity();
    std::map<LogicalMask, std::pair<double, std::size_t>> best_by_coset;
    for (std::size_t idx = 0; idx < states.size(); ++idx) {
        bool nonzero = false;
        for (int slot = 0; slot < term_col.active_nonzero_count; ++slot) {
            if (states[idx].key.det[static_cast<std::size_t>(slot)] != 0) {
                nonzero = true;
                break;
            }
        }
        if (nonzero) continue;
        if (states[idx].logmass > best_lm) {
            best_lm = states[idx].logmass;
            best_term_idx = idx;
        }
        if (collect_all_cosets) {
            LogicalMask lm_key{};
            std::copy(states[idx].key.logical.begin(), states[idx].key.logical.end(), lm_key.begin());
            auto it_c = best_by_coset.find(lm_key);
            if (it_c == best_by_coset.end() || states[idx].logmass > it_c->second.first) {
                best_by_coset[lm_key] = {states[idx].logmass, idx};
            }
        }
    }
    if (best_term_idx == static_cast<std::size_t>(-1)) {
        out.wall_s = now_seconds() - t0;
        return out;
    }

    auto backtrack_idx = [&](std::size_t term_idx, std::vector<int>& dst_cols) {
        dst_cols.clear();
        std::uint32_t cur = static_cast<std::uint32_t>(term_idx);
        for (std::size_t rev = n_cols; rev > 0; --rev) {
            const std::size_t col_idx = rev - 1;
            if (step_toggled[col_idx][cur]) {
                dst_cols.push_back(model.columns[col_idx].original_column_index);
            }
            cur = step_parent[col_idx][cur];
        }
        std::sort(dst_cols.begin(), dst_cols.end());
    };

    out.ok = true;
    out.best_logmass = best_lm;
    backtrack_idx(best_term_idx, out.toggled_orig_cols);
    if (collect_all_cosets) {
        for (const auto& kv : best_by_coset) {
            std::vector<int> cols_l;
            backtrack_idx(kv.second.second, cols_l);
            out.coset_reps[kv.first] = {kv.second.first, std::move(cols_l)};
        }
    }
    out.wall_s = now_seconds() - t0;
    return out;
}

ViterbiSupportResult decode_viterbi_support_native(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    bool collect_all_cosets = false
) {
    if (!model.has_completion_constraints && !model.force_full_key && model.active4_supported && model.n_limbs > kCompactLimbs) {
        if (use_compact_logical_float_key(model)) {
            if (model.max_active_limbs <= 4 && !detector4_disabled()) {
                return decode_viterbi_active4_support_impl<1, 4>(
                    model, guide_no_error_log_const, guide_toggle_logodds, syndrome, K, Delta, score_alpha, collect_all_cosets
                );
            }
            return decode_viterbi_active4_support_impl<1, kCompactLimbs>(
                model, guide_no_error_log_const, guide_toggle_logodds, syndrome, K, Delta, score_alpha, collect_all_cosets
            );
        }
        return decode_viterbi_active4_support_impl<kMaxLogicalLimbs, kCompactLimbs>(
            model, guide_no_error_log_const, guide_toggle_logodds, syndrome, K, Delta, score_alpha, collect_all_cosets
        );
    }

    const double t0 = now_seconds();
    ViterbiSupportResult out;
    const std::size_t n_cols = model.columns.size();

    std::vector<DualState> states;
    states.push_back(DualState{State{Key{}, 0.0, 0.0}, 0.0});
    std::vector<ViterbiCand> merged;
    std::vector<std::size_t> survivor_indices;
    std::vector<std::size_t> merge_bucket_indices;
    std::vector<std::uint32_t> merge_bucket_generations;
    std::uint32_t merge_generation = 1;

    std::vector<std::vector<std::uint32_t>> step_parent(n_cols);
    std::vector<std::vector<std::uint8_t>> step_toggled(n_cols);

    KeyEqual key_equal{model.n_limbs};
    KeyLess key_less{model.n_limbs};

    for (std::size_t col_idx = 0; col_idx < n_cols; ++col_idx) {
        const Column& column = model.columns[col_idx];
        const double p_no = column.no_error_log_const;
        const double p_tog = column.toggle_logodds;
        const double g_no = guide_no_error_log_const[col_idx];
        const double g_tog = guide_toggle_logodds[col_idx];

        merged.clear();
        merged.reserve(states.size() * 2);
        std::size_t merge_bucket_mask = 0;
        bool use_merge_index = false;

        auto emit = [&](const Key& key, double phys_lm, double guide_lm, double parity_lo, std::uint32_t p_idx, std::uint8_t tog) {
            if (!use_merge_index) {
                for (ViterbiCand& ex : merged) {
                    if (key_equal(ex.key, key)) {
                        if (phys_lm > ex.phys_logmass) {
                            ex.phys_logmass = phys_lm;
                            ex.parent_idx = p_idx;
                            ex.toggled = tog;
                        }
                        if (guide_lm > ex.guide_logmass) ex.guide_logmass = guide_lm;
                        return;
                    }
                }
                if (merged.size() < kLinearMergeLimit) {
                    merged.push_back(ViterbiCand{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity(), p_idx, tog});
                    return;
                }
                const std::size_t bucket_count = merge_bucket_count_for(states.size() * 2 + 2);
                if (merge_bucket_indices.size() < bucket_count) {
                    merge_bucket_indices.resize(bucket_count, 0);
                    merge_bucket_generations.resize(bucket_count, 0);
                }
                merge_generation += 1U;
                if (merge_generation == 0) {
                    std::fill(merge_bucket_generations.begin(), merge_bucket_generations.end(), 0);
                    merge_generation = 1;
                }
                merge_bucket_mask = bucket_count - 1U;
                for (std::size_t idx = 0; idx < merged.size(); ++idx) {
                    std::size_t slot = hash_key_for_column(merged[idx].key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
                    while (merge_bucket_generations[slot] == merge_generation) slot = (slot + 1U) & merge_bucket_mask;
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = idx;
                }
                use_merge_index = true;
            }
            std::size_t slot = hash_key_for_column(key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    const std::size_t idx = merged.size();
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = idx;
                    merged.push_back(ViterbiCand{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity(), p_idx, tog});
                    return;
                }
                ViterbiCand& ex = merged[merge_bucket_indices[slot]];
                if (key_equal_for_column(ex.key, key, column, model.n_limbs)) {
                    if (phys_lm > ex.phys_logmass) {
                        ex.phys_logmass = phys_lm;
                        ex.parent_idx = p_idx;
                        ex.toggled = tog;
                    }
                    if (guide_lm > ex.guide_logmass) ex.guide_logmass = guide_lm;
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
            }
        };

        const bool toggle_finite = std::isfinite(p_tog);
        for (std::size_t p_idx = 0; p_idx < states.size(); ++p_idx) {
            const DualState& parent = states[p_idx];
            const auto acc = closure_acceptance_sparse(parent.key, column, syndrome, toggle_finite);
            if (!acc.first && !acc.second) continue;
            const auto pp = child_parities_fast(parent, column, syndrome);
            if (acc.first) {
                Key no_key;
                fill_no_child_key(no_key, parent.key, column, model.n_limbs, parent.key.logical);
                emit(no_key, parent.logmass + p_no, parent.guide_logmass + g_no, pp.first, static_cast<std::uint32_t>(p_idx), 0);
            }
            if (acc.second) {
                Key tog_key;
                fill_toggle_child_key(
                    tog_key, parent.key, column, model.n_limbs,
                    logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs)
                );
                emit(tog_key, parent.logmass + p_no + p_tog, parent.guide_logmass + g_no + g_tog, pp.second, static_cast<std::uint32_t>(p_idx), 1);
            }
        }
        if (merged.empty()) {
            out.wall_s = now_seconds() - t0;
            return out;
        }

        double best_score = -std::numeric_limits<double>::infinity();
        for (auto& c : merged) {
            c.score = c.guide_logmass + score_alpha * c.parity_logodds;
            if (c.score > best_score) best_score = c.score;
        }
        const double cutoff = best_score - Delta;
        survivor_indices.clear();
        survivor_indices.reserve(merged.size());
        for (std::size_t idx = 0; idx < merged.size(); ++idx) {
            if (merged[idx].score >= cutoff) survivor_indices.push_back(idx);
        }
        auto better_idx = [&](std::size_t a, std::size_t b) {
            const auto& lhs = merged[a];
            const auto& rhs = merged[b];
            if (lhs.score != rhs.score) return lhs.score > rhs.score;
            if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
            return key_less(lhs.key, rhs.key);
        };
        if (static_cast<int>(survivor_indices.size()) > K) {
            std::nth_element(survivor_indices.begin(), survivor_indices.begin() + K, survivor_indices.end(), better_idx);
            survivor_indices.resize(static_cast<std::size_t>(K));
        }

        auto& sp = step_parent[col_idx];
        auto& st = step_toggled[col_idx];
        sp.resize(survivor_indices.size());
        st.resize(survivor_indices.size());
        states.clear();
        states.reserve(survivor_indices.size());
        for (std::size_t k = 0; k < survivor_indices.size(); ++k) {
            const auto& s = merged[survivor_indices[k]];
            sp[k] = s.parent_idx;
            st[k] = s.toggled;
            states.push_back(DualState{State{s.key, s.phys_logmass, s.parity_logodds}, s.guide_logmass});
        }
    }

    std::size_t best_term_idx = static_cast<std::size_t>(-1);
    double best_lm = -std::numeric_limits<double>::infinity();
    std::map<LogicalMask, std::pair<double, std::size_t>> best_by_coset;
    for (std::size_t idx = 0; idx < states.size(); ++idx) {
        if (!det_zero(states[idx].key, model.n_limbs)) continue;
        if (states[idx].logmass > best_lm) {
            best_lm = states[idx].logmass;
            best_term_idx = idx;
        }
        if (collect_all_cosets) {
            const LogicalMask& lm = states[idx].key.logical;
            auto it = best_by_coset.find(lm);
            if (it == best_by_coset.end() || states[idx].logmass > it->second.first) {
                best_by_coset[lm] = {states[idx].logmass, idx};
            }
        }
    }
    if (best_term_idx == static_cast<std::size_t>(-1)) {
        out.wall_s = now_seconds() - t0;
        return out;
    }

    auto backtrack_idx = [&](std::size_t term_idx, std::vector<int>& dst) {
        dst.clear();
        std::uint32_t cur = static_cast<std::uint32_t>(term_idx);
        for (std::size_t rev = n_cols; rev > 0; --rev) {
            const std::size_t col_idx = rev - 1;
            if (step_toggled[col_idx][cur]) {
                dst.push_back(model.columns[col_idx].original_column_index);
            }
            cur = step_parent[col_idx][cur];
        }
        std::sort(dst.begin(), dst.end());
    };

    out.ok = true;
    out.best_logmass = best_lm;
    backtrack_idx(best_term_idx, out.toggled_orig_cols);
    if (collect_all_cosets) {
        for (const auto& kv : best_by_coset) {
            std::vector<int> cols_c;
            backtrack_idx(kv.second.second, cols_c);
            out.coset_reps[kv.first] = {kv.second.first, std::move(cols_c)};
        }
    }
    out.wall_s = now_seconds() - t0;
    return out;
}

// ============================================================================
// Zero-Allocation Resumable BP + Coupled X<->Z Bayes Engine in C++
// ============================================================================

struct JacobianTable {
    double vals[4098];
    JacobianTable() noexcept {
        for (int i = 0; i <= 4097; ++i) {
            vals[i] = std::log1p(std::exp(-static_cast<double>(i) * (1.0 / 256.0)));
        }
    }
};
static const JacobianTable kJacTable{};

inline double log1p_exp_neg_inline(double u) noexcept {
    const double scaled = u * 256.0;
    const int idx = static_cast<int>(scaled);
    const double frac = scaled - static_cast<double>(idx);
    return kJacTable.vals[idx] + frac * (kJacTable.vals[idx + 1] - kJacTable.vals[idx]);
}

inline double boxplus_finite(double a, double b) noexcept {
    const double x = std::abs(a);
    const double y = std::abs(b);
    const double hi = std::min(x, y);
    const double diff = std::abs(x - y);
    double mag = hi;
    if (__builtin_expect(diff < 40.0, 1)) {
        const double sum = x + y;
        const double s1 = (sum >= 40.0) ? 0.0 : std::log1p(std::exp(-sum));
        const double s2 = std::log1p(std::exp(-diff));
        mag = std::max(0.0, hi + s1 - s2);
    }
    return ((a < 0.0) != (b < 0.0)) ? -mag : mag;
}

inline double sigmoid_neg_fast(double l) noexcept {
    if (l >= 0.0) {
        const double z = std::exp(-l);
        return z / (1.0 + z);
    }
    const double z = std::exp(l);
    return 1.0 / (1.0 + z);
}

inline float log1p_exp_neg_f32(float u) noexcept {
    // Pure-NEON register minimax degree-5 polynomial on [0, 8.5] (0 branches, 0 fcvtzs, 0 memory loads, exact ln(2) at u=0, max err < 2.9e-3)
    const float t = std::max(0.0f, 1.0f - u * (1.0f / 8.5f));
    const float t2 = t * t;
    const float p = -0.16593958f + t * (1.35346126f + t * (-3.14232690f + t * 2.64795240f));
    return t2 * p;
}

inline float boxplus_f32(float a, float b) noexcept {
    const float x = std::abs(a);
    const float y = std::abs(b);
    const float hi = std::min(x, y);
    const float diff = std::abs(x - y);
    const float sum = x + y;
    const float s1 = log1p_exp_neg_f32(sum);
    const float s2 = log1p_exp_neg_f32(diff);
    const float mag = std::max(0.0f, hi + s1 - s2);
    return ((a < 0.0f) != (b < 0.0f)) ? -mag : mag;
}

struct FastBP {
    int m = 0, n = 0;
    std::vector<int> starts, columns, cstarts, edges, col_rows;
    std::vector<double> prob, prior;
    std::vector<double> v, c, post, best_post, sum_abs, pref_buf;
    std::vector<float> prior_f32, post_f32, best_post_f32, c_f32, v_f32;
    std::vector<float> relay_prior_f32, relay_mem_f32, relay_base_post_f32, relay_marginal_f32;
    std::array<std::vector<int>, 3> relay_sol_toggles;
    std::array<double, 3> relay_sol_ll{};
    int relay_n_conv = 0;
    std::vector<unsigned char> target, row_syn, neg_col;
    std::vector<std::uint32_t> col_stamp, row_stamp;
    std::vector<int> dirty_cols, active_checks, dirty_neg_cols;
    std::uint32_t stamp_counter = 1;
    int prior_tag = 0;
    int noncoupled_tag = 0;
    int noncoupled_f32_tag = 0;
    bool prior_all_pos = false;
    bool neg_cols_dirty_all = true;
    bool sum_abs_valid = false;
    bool prior_f32_valid = false;
    bool last_run_f32 = false;

    void init(int m_in, int n_in, const int* st_ptr, const int* col_ptr, const double* p_ptr) {
        m = m_in;
        n = n_in;
        starts.assign(st_ptr, st_ptr + m + 1);
        const int nnz = starts[m];
        columns.assign(col_ptr, col_ptr + nnz);
        cstarts.assign(n + 1, 0);
        int max_row_len = 64;
        for (int r = 0; r < m; ++r) {
            const int rlen = starts[r + 1] - starts[r];
            if (rlen > max_row_len) max_row_len = rlen;
            for (int e = starts[r]; e < starts[r + 1]; ++e) {
                ++cstarts[columns[e] + 1];
            }
        }
        for (int j = 0; j < n; ++j) cstarts[j + 1] += cstarts[j];
        auto next = cstarts;
        edges.resize(nnz);
        col_rows.resize(nnz);
        for (int r = 0; r < m; ++r) {
            for (int e = starts[r]; e < starts[r + 1]; ++e) {
                const int dst = next[columns[e]]++;
                edges[dst] = e;
                col_rows[dst] = r;
            }
        }

        prob.resize(n);
        prior.resize(n);
        v.resize(nnz);
        c.resize(nnz);
        post.resize(n);
        best_post.resize(n);
        sum_abs.resize(n);
        pref_buf.resize(static_cast<std::size_t>(max_row_len));
        prior_f32.resize(n);
        post_f32.resize(n);
        best_post_f32.resize(n);
        c_f32.resize(nnz);
        v_f32.resize(nnz);
        relay_prior_f32.resize(n);
        relay_mem_f32.resize(n);
        relay_base_post_f32.resize(n);
        relay_marginal_f32.assign(n, 0.0f);
        for (auto& st : relay_sol_toggles) st.reserve(128);
        target.resize(m);
        row_syn.resize(m);
        neg_col.resize(n);
        col_stamp.assign(n, 0U);
        row_stamp.assign(m, 0U);
        dirty_cols.reserve(n);
        active_checks.reserve(m);
        dirty_neg_cols.reserve(256);
        set_priors(p_ptr);
    }

    std::uint32_t next_stamp() noexcept {
        if (++stamp_counter == 0U) {
            std::fill(col_stamp.begin(), col_stamp.end(), 0U);
            std::fill(row_stamp.begin(), row_stamp.end(), 0U);
            stamp_counter = 1U;
        }
        return stamp_counter;
    }

    void ensure_prior_f32() noexcept {
        if (prior_f32_valid) return;
        for (int j = 0; j < n; ++j) prior_f32[j] = static_cast<float>(prior[j]);
        prior_f32_valid = true;
    }

    void set_priors(const double* p_ptr) noexcept {
        prior_tag = 0;
        noncoupled_tag = 0;
        noncoupled_f32_tag = 0;
        prior_f32_valid = false;
        bool all_pos = true;
        for (int j = 0; j < n; ++j) {
            const double p = std::min(1.0 - 1e-12, std::max(1e-12, p_ptr[j]));
            prob[j] = p;
            const double lp = std::log((1.0 - p) / p);
            prior[j] = lp;
            if (__builtin_expect(lp <= 0.0, 0)) all_pos = false;
        }
        prior_all_pos = all_pos;
    }

    void set_priors_precomputed(
        const double* p_ptr,
        const double* l_ptr,
        int tag = 0,
        bool known_all_pos = true,
        const float* lf_ptr = nullptr
    ) noexcept {
        if (tag != 0 && prior_tag == tag) {
            if (lf_ptr != nullptr && !prior_f32_valid) {
                std::memcpy(prior_f32.data(), lf_ptr, static_cast<std::size_t>(n) * sizeof(float));
                noncoupled_f32_tag = tag;
                prior_f32_valid = true;
            }
            return;
        }
        std::memcpy(prob.data(), p_ptr, static_cast<std::size_t>(n) * sizeof(double));
        std::memcpy(prior.data(), l_ptr, static_cast<std::size_t>(n) * sizeof(double));
        prior_tag = tag;
        noncoupled_tag = tag;
        prior_all_pos = known_all_pos;
        if (lf_ptr != nullptr) {
            std::memcpy(prior_f32.data(), lf_ptr, static_cast<std::size_t>(n) * sizeof(float));
            noncoupled_f32_tag = tag;
            prior_f32_valid = true;
        } else {
            noncoupled_f32_tag = 0;
            prior_f32_valid = false;
        }
    }

    void set_priors_subset(
        const double* base_p_ptr,
        const double* base_l_ptr,
        const double* dyn_p_ptr,
        const std::vector<int>& coupled_cols,
        int base_tag = 0,
        const float* base_lf_ptr = nullptr
    ) noexcept {
        if (base_tag == 0 || noncoupled_tag != base_tag) {
            std::memcpy(prob.data(), base_p_ptr, static_cast<std::size_t>(n) * sizeof(double));
            std::memcpy(prior.data(), base_l_ptr, static_cast<std::size_t>(n) * sizeof(double));
            noncoupled_tag = base_tag;
        }
        if (base_lf_ptr != nullptr) {
            if (base_tag == 0 || noncoupled_f32_tag != base_tag) {
                std::memcpy(prior_f32.data(), base_lf_ptr, static_cast<std::size_t>(n) * sizeof(float));
                noncoupled_f32_tag = base_tag;
            }
            prior_f32_valid = true;
        } else {
            noncoupled_f32_tag = 0;
            prior_f32_valid = false;
        }
        prior_tag = 0;
        bool all_pos = true;
        for (int j : coupled_cols) {
            const double p = std::min(1.0 - 1e-12, std::max(1e-12, dyn_p_ptr[j]));
            prob[j] = p;
            const double lp = std::log((1.0 - p) / p);
            prior[j] = lp;
            if (base_lf_ptr != nullptr) prior_f32[j] = static_cast<float>(lp);
            if (__builtin_expect(lp <= 0.0, 0)) all_pos = false;
        }
        prior_all_pos = all_pos;
    }

    void compute_sum_abs() noexcept {
        if (sum_abs_valid) return;
        if (last_run_f32) {
            for (int j = 0; j < n; ++j) {
                float as = 0.0f;
                for (int a = cstarts[j]; a < cstarts[j + 1]; ++a) as += std::abs(c_f32[edges[a]]);
                sum_abs[j] = static_cast<double>(as);
            }
        } else {
            for (int j = 0; j < n; ++j) {
                double as = 0.0;
                for (int a = cstarts[j]; a < cstarts[j + 1]; ++a) as += std::abs(c[edges[a]]);
                sum_abs[j] = as;
            }
        }
        sum_abs_valid = true;
    }

    int run(
        const unsigned char* syn_ptr,
        int sum_product,
        int schedule,
        int max_iters,
        double scale,
        bool early_stop,
        int& out_iters,
        bool use_min_rw_snapshot = false,
        int stall_limit = 0
    ) noexcept {
        std::memcpy(target.data(), syn_ptr, static_cast<std::size_t>(m));
        std::memcpy(row_syn.data(), syn_ptr, static_cast<std::size_t>(m));
        std::memcpy(post.data(), prior.data(), static_cast<std::size_t>(n) * sizeof(double));
        std::memset(c.data(), 0, c.size() * sizeof(double));
        if (neg_cols_dirty_all) {
            std::memset(neg_col.data(), 0, static_cast<std::size_t>(n));
            neg_cols_dirty_all = false;
        } else {
            for (int col : dirty_neg_cols) neg_col[col] = 0;
        }
        dirty_neg_cols.clear();
        sum_abs_valid = false;
        last_run_f32 = false;
        if (schedule == 0) {
            for (std::size_t e = 0; e < v.size(); ++e) v[e] = prior[columns[e]];
        }

        if (__builtin_expect(!prior_all_pos, 0)) {
            for (int j = 0; j < n; ++j) {
                if (__builtin_expect(post[j] <= 0.0, 0)) {
                    neg_col[j] = 1;
                    dirty_neg_cols.push_back(j);
                    for (int k = cstarts[j]; k < cstarts[j + 1]; ++k) {
                        row_syn[col_rows[k]] ^= 1U;
                    }
                }
            }
        }
        int weight = 0;
        for (int r = 0; r < m; ++r) weight += row_syn[r];

        auto update_post = [&](int col, double new_p) noexcept {
            post[col] = new_p;
            const unsigned char nn = static_cast<unsigned char>(new_p <= 0.0);
            if (__builtin_expect(nn != neg_col[col], 0)) {
                neg_col[col] = nn;
                if (nn && !neg_cols_dirty_all) {
                    if (dirty_neg_cols.size() < 512) {
                        dirty_neg_cols.push_back(col);
                    } else {
                        neg_cols_dirty_all = true;
                    }
                }
                const int cs = cstarts[col], ct = cstarts[col + 1];
                for (int k = cs; k < ct; ++k) {
                    const int rr = col_rows[k];
                    const unsigned char ns = row_syn[rr] ^ 1U;
                    row_syn[rr] = ns;
                    weight += ns ? 1 : -1;
                }
            }
        };

        const int init_weight = weight;
        int min_weight = m + 1;
        int no_improve = 0;
        out_iters = 0;
        active_checks.clear();
        std::vector<double> prev_post_zero;
        if (init_weight == 0 && early_stop) prev_post_zero.resize(static_cast<std::size_t>(n));

        for (int it = 1; it <= max_iters; ++it) {
            if (init_weight == 0 && early_stop && n > 0) {
                std::memcpy(prev_post_zero.data(), post.data(), static_cast<std::size_t>(n) * sizeof(double));
            }
            out_iters = it;
            if (schedule == 0) {
                // Flooding
                for (int r = 0; r < m; ++r) {
                    const int s = starts[r], t = starts[r + 1];
                    const int len = t - s;
                    if (len <= 0) continue;
                    if (sum_product) {
                        if (len == 1) {
                            c[s] = target[r] ? -36.0 : 36.0;
                        } else {
                            double pref = v[s];
                            for (int e = s + 1; e < t - 1; ++e) {
                                c[e] = pref;
                                pref = boxplus_finite(pref, v[e]);
                            }
                            const double sgn = target[r] ? -1.0 : 1.0;
                            c[t - 1] = pref * sgn;
                            double suff = v[t - 1];
                            for (int e = t - 2; e > s; --e) {
                                c[e] = boxplus_finite(c[e], suff) * sgn;
                                suff = boxplus_finite(suff, v[e]);
                            }
                            c[s] = suff * sgn;
                        }
                    } else {
                        int sign = target[r];
                        double mn = std::numeric_limits<double>::max();
                        for (int e = s; e < t; ++e) {
                            sign += (v[e] <= 0.0);
                            c[e] = mn;
                            mn = std::min(mn, std::abs(v[e]));
                        }
                        mn = std::numeric_limits<double>::max();
                        for (int e = t - 1; e >= s; --e) {
                            c[e] = std::min(mn, c[e]) * (((sign + (v[e] <= 0.0)) & 1) ? -1.0 : 1.0) * scale;
                            mn = std::min(mn, std::abs(v[e]));
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    double tot = prior[j];
                    const int cs = cstarts[j], ct = cstarts[j + 1];
                    for (int a = cs; a < ct; ++a) {
                        const int e = edges[a];
                        v[e] = tot;
                        tot += c[e];
                    }
                    update_post(j, tot);
                    double suff = 0.0;
                    for (int a = ct - 1; a >= cs; --a) {
                        const int e = edges[a];
                        v[e] += suff;
                        suff += c[e];
                    }
                }
            } else {
                // Check-serial Gauss-Seidel (0-ULP exact with O(1) incremental syndrome tracking)
                for (int r = 0; r < m; ++r) {
                    const int s = starts[r], t = starts[r + 1];
                    const int len = t - s;
                    if (len <= 0) continue;
                    if (sum_product) {
                        if (len == 1) {
                            const int col0 = columns[s];
                            const double ve = post[col0] - c[s];
                            const double nc = target[r] ? -36.0 : 36.0;
                            c[s] = nc;
                            update_post(col0, ve + nc);
                        } else {
                            const double v0 = post[columns[s]] - c[s];
                            v[s] = v0;
                            double pref = v0;
                            for (int e = s + 1; e < t - 1; ++e) {
                                const double ve = post[columns[e]] - c[e];
                                v[e] = ve;
                                c[e] = pref;
                                pref = boxplus_finite(pref, ve);
                            }
                            const int col_last = columns[t - 1];
                            const double v_last = post[col_last] - c[t - 1];
                            const double sgn = target[r] ? -1.0 : 1.0;
                            const double nc_last = pref * sgn;
                            c[t - 1] = nc_last;
                            update_post(col_last, v_last + nc_last);
                            double suff = v_last;
                            for (int e = t - 2; e > s; --e) {
                                const int col = columns[e];
                                const double nc = boxplus_finite(c[e], suff) * sgn;
                                suff = boxplus_finite(suff, v[e]);
                                c[e] = nc;
                                update_post(col, v[e] + nc);
                            }
                            const int col_first = columns[s];
                            const double nc_first = suff * sgn;
                            c[s] = nc_first;
                            update_post(col_first, v0 + nc_first);
                        }
                    } else {
                        for (int e = s; e < t; ++e) v[e] = post[columns[e]] - c[e];
                        int sign = target[r];
                        double mn1 = std::numeric_limits<double>::max();
                        double mn2 = std::numeric_limits<double>::max();
                        int min_e = -1;
                        for (int e = s; e < t; ++e) {
                            const double ve = v[e];
                            sign += (ve <= 0.0);
                            const double av = std::abs(ve);
                            if (av < mn1) {
                                mn2 = mn1;
                                mn1 = av;
                                min_e = e;
                            } else if (av < mn2) {
                                mn2 = av;
                            }
                        }
                        for (int e = t - 1; e >= s; --e) {
                            const int col = columns[e];
                            const double mag = (e == min_e) ? mn2 : mn1;
                            const double nc = mag * (((sign + (v[e] <= 0.0)) & 1) ? -scale : scale);
                            c[e] = nc;
                            update_post(col, v[e] + nc);
                        }
                    }
                }
            }

            if (early_stop && weight == 0) {
                if (init_weight == 0) {
                    double max_diff = 0.0;
                    for (int j = 0; j < n; ++j) {
                        const double pc = std::clamp(prev_post_zero[static_cast<std::size_t>(j)], -35.0, 35.0);
                        const double cc = std::clamp(post[static_cast<std::size_t>(j)], -35.0, 35.0);
                        const double df = std::abs(cc - pc);
                        if (df > max_diff) max_diff = df;
                    }
                    if (max_diff < 1e-7) break;
                } else {
                    constexpr double kEps = std::numeric_limits<double>::epsilon();
                    bool all_resolved = true;
                    for (int j = 0; j < n; ++j) {
                        const double tol = 64.0 * kEps * std::max(1.0, std::abs(prior[j]));
                        if (!(std::abs(post[j]) > tol)) {
                            all_resolved = false;
                            break;
                        }
                    }
                    if (all_resolved) break;
                }
            }

            if (use_min_rw_snapshot) {
                if (weight < min_weight) {
                    min_weight = weight;
                    no_improve = 0;
                    std::memcpy(best_post.data(), post.data(), static_cast<std::size_t>(n) * sizeof(double));
                } else {
                    if (weight == min_weight && it <= 10) {
                        std::memcpy(best_post.data(), post.data(), static_cast<std::size_t>(n) * sizeof(double));
                    }
                    ++no_improve;
                }
            } else {
                if (weight < min_weight) {
                    min_weight = weight;
                    no_improve = 0;
                } else {
                    ++no_improve;
                }
            }
            if (stall_limit > 0 && it >= 5 && no_improve >= stall_limit) break;
        }
        if (use_min_rw_snapshot && weight > 0 && min_weight <= m) {
            std::memcpy(post.data(), best_post.data(), static_cast<std::size_t>(n) * sizeof(double));
            sum_abs_valid = false;
            return min_weight;
        }
        return weight;
    }

    int run_f32(
        const unsigned char* syn_ptr,
        int sum_product,
        int schedule,
        int max_iters,
        float scale_f,
        bool early_stop,
        int& out_iters,
        bool use_min_rw_snapshot = false,
        int stall_limit = 0,
        const float* custom_prior_f32 = nullptr,
        bool sync_double_post = true,
        bool custom_all_pos = false,
        float polish_margin = 0.0f
    ) noexcept {
        if (custom_prior_f32 == nullptr) ensure_prior_f32();
        const float* pr = custom_prior_f32 ? custom_prior_f32 : prior_f32.data();

        std::memcpy(target.data(), syn_ptr, static_cast<std::size_t>(m));
        std::memcpy(row_syn.data(), syn_ptr, static_cast<std::size_t>(m));
        std::memcpy(post_f32.data(), pr, static_cast<std::size_t>(n) * sizeof(float));
        std::memset(c_f32.data(), 0, c_f32.size() * sizeof(float));
        if (neg_cols_dirty_all) {
            std::memset(neg_col.data(), 0, static_cast<std::size_t>(n));
            neg_cols_dirty_all = false;
        } else {
            for (int col : dirty_neg_cols) neg_col[col] = 0;
        }
        dirty_neg_cols.clear();
        sum_abs_valid = false;
        last_run_f32 = true;
        if (schedule == 0) {
            for (std::size_t e = 0; e < v_f32.size(); ++e) v_f32[e] = pr[columns[e]];
        }

        const bool check_init_neg = custom_prior_f32 ? (!custom_all_pos) : (!prior_all_pos);
        if (__builtin_expect(check_init_neg, 0)) {
            for (int j = 0; j < n; ++j) {
                if (__builtin_expect(post_f32[j] <= 0.0f, 0)) {
                    neg_col[j] = 1;
                    if (dirty_neg_cols.size() < 512) {
                        dirty_neg_cols.push_back(j);
                    } else {
                        neg_cols_dirty_all = true;
                    }
                    for (int k = cstarts[j]; k < cstarts[j + 1]; ++k) {
                        row_syn[col_rows[k]] ^= 1U;
                    }
                }
            }
        }
        int weight = 0;
        for (int r = 0; r < m; ++r) weight += row_syn[r];

        auto update_post_f32 = [&](int col, float new_p) noexcept {
            post_f32[col] = new_p;
            const unsigned char nn = static_cast<unsigned char>(new_p <= 0.0f);
            if (__builtin_expect(nn != neg_col[col], 0)) {
                neg_col[col] = nn;
                if (nn && !neg_cols_dirty_all) {
                    if (dirty_neg_cols.size() < 512) {
                        dirty_neg_cols.push_back(col);
                    } else {
                        neg_cols_dirty_all = true;
                    }
                }
                const int cs = cstarts[col], ct = cstarts[col + 1];
                for (int k = cs; k < ct; ++k) {
                    const int rr = col_rows[k];
                    const unsigned char ns = row_syn[rr] ^ 1U;
                    row_syn[rr] = ns;
                    weight += ns ? 1 : -1;
                }
            }
        };

        const int init_weight = weight;
        int min_weight = m + 1;
        int no_improve = 0;
        int polished = 0;
        out_iters = 0;
        std::vector<float> prev_post_zero_f32;
        if (init_weight == 0 && early_stop) prev_post_zero_f32.resize(static_cast<std::size_t>(n));
        alignas(16) float v_stack[132];
        alignas(16) float p01_buf[33], p23_buf[33], blk_buf[33], blk_ex_buf[33], nc_buf[132];

        for (int it = 1; it <= max_iters; ++it) {
            if (init_weight == 0 && early_stop && n > 0) {
                std::memcpy(prev_post_zero_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
            }
            out_iters = it;
            if (schedule == 0) {
                for (int r = 0; r < m; ++r) {
                    const int s = starts[r], t = starts[r + 1];
                    const int len = t - s;
                    if (len <= 0) continue;
                    if (sum_product) {
                        if (len == 1) {
                            c_f32[s] = target[r] ? -36.0f : 36.0f;
                        } else {
                            float pref = v_f32[s];
                            for (int e = s + 1; e < t - 1; ++e) {
                                c_f32[e] = pref;
                                pref = boxplus_f32(pref, v_f32[e]);
                            }
                            const float sgn = target[r] ? -1.0f : 1.0f;
                            c_f32[t - 1] = pref * sgn;
                            float suff = v_f32[t - 1];
                            for (int e = t - 2; e > s; --e) {
                                c_f32[e] = boxplus_f32(c_f32[e], suff) * sgn;
                                suff = boxplus_f32(suff, v_f32[e]);
                            }
                            c_f32[s] = suff * sgn;
                        }
                    } else {
                        int sign = target[r];
                        float mn1 = std::numeric_limits<float>::max();
                        float mn2 = std::numeric_limits<float>::max();
                        int min_e = -1;
                        for (int e = s; e < t; ++e) {
                            const float ve = v_f32[e];
                            sign += (ve <= 0.0f);
                            const float av = std::abs(ve);
                            if (av < mn1) {
                                mn2 = mn1;
                                mn1 = av;
                                min_e = e;
                            } else if (av < mn2) {
                                mn2 = av;
                            }
                        }
                        for (int e = t - 1; e >= s; --e) {
                            const float ve = v_f32[e];
                            const float mag = (e == min_e) ? mn2 : mn1;
                            c_f32[e] = mag * (((sign + (ve <= 0.0f)) & 1) ? -scale_f : scale_f);
                        }
                    }
                }
                for (int j = 0; j < n; ++j) {
                    float tot = pr[j];
                    const int cs = cstarts[j], ct = cstarts[j + 1];
                    for (int a = cs; a < ct; ++a) {
                        const int e = edges[a];
                        v_f32[e] = tot;
                        tot += c_f32[e];
                    }
                    update_post_f32(j, tot);
                    float suff = 0.0f;
                    for (int a = ct - 1; a >= cs; --a) {
                        const int e = edges[a];
                        v_f32[e] += suff;
                        suff += c_f32[e];
                    }
                }
            } else {
                for (int r = 0; r < m; ++r) {
                    const int s = starts[r], t = starts[r + 1];
                    const int len = t - s;
                    if (len <= 0) continue;
                    float* v_row = (__builtin_expect(len <= 128, 1)) ? v_stack : (v_f32.data() + s);
                    if (sum_product) {
                        if (len == 1) {
                            const int col0 = columns[s];
                            const float ve = post_f32[col0] - c_f32[s];
                            const float nc = target[r] ? -36.0f : 36.0f;
                            c_f32[s] = nc;
                            update_post_f32(col0, ve + nc);
                        } else if (__builtin_expect(len >= 8 && len <= 128, 1)) {
                            // Block-4 Tree NEON boxplus: breaks length-35 serial dependency into independent 4-blocks + short nb-scan
                            const int nb = (len + 3) >> 2;
                            const int pad_len = nb << 2;
                            for (int k = 0; k < len; ++k) {
                                const int e = s + k;
                                v_stack[k] = post_f32[columns[e]] - c_f32[e];
                            }
                            for (int k = len; k < pad_len; ++k) v_stack[k] = 1024.0f;
                            for (int g = 0; g < nb; ++g) {
                                const float a0 = v_stack[4 * g + 0];
                                const float a1 = v_stack[4 * g + 1];
                                const float a2 = v_stack[4 * g + 2];
                                const float a3 = v_stack[4 * g + 3];
                                const float q01 = boxplus_f32(a0, a1);
                                const float q23 = boxplus_f32(a2, a3);
                                p01_buf[g] = q01;
                                p23_buf[g] = q23;
                                blk_buf[g] = boxplus_f32(q01, q23);
                            }
                            float bpref = blk_buf[0];
                            for (int g = 1; g < nb - 1; ++g) {
                                blk_ex_buf[g] = bpref;
                                bpref = boxplus_f32(bpref, blk_buf[g]);
                            }
                            blk_ex_buf[nb - 1] = bpref;
                            float bsuff = blk_buf[nb - 1];
                            for (int g = nb - 2; g > 0; --g) {
                                blk_ex_buf[g] = boxplus_f32(blk_ex_buf[g], bsuff);
                                bsuff = boxplus_f32(bsuff, blk_buf[g]);
                            }
                            blk_ex_buf[0] = bsuff;
                            const float sgn = target[r] ? -1.0f : 1.0f;
                            for (int g = 0; g < nb; ++g) {
                                const float ex = blk_ex_buf[g];
                                const float lh = boxplus_f32(ex, p23_buf[g]);
                                const float rh = boxplus_f32(ex, p01_buf[g]);
                                nc_buf[4 * g + 0] = boxplus_f32(lh, v_stack[4 * g + 1]) * sgn;
                                nc_buf[4 * g + 1] = boxplus_f32(lh, v_stack[4 * g + 0]) * sgn;
                                nc_buf[4 * g + 2] = boxplus_f32(rh, v_stack[4 * g + 3]) * sgn;
                                nc_buf[4 * g + 3] = boxplus_f32(rh, v_stack[4 * g + 2]) * sgn;
                            }
                            for (int k = 0; k < len; ++k) {
                                const int e = s + k;
                                const float nc = nc_buf[k];
                                c_f32[e] = nc;
                                update_post_f32(columns[e], v_stack[k] + nc);
                            }
                        } else {
                            const float v0 = post_f32[columns[s]] - c_f32[s];
                            v_row[0] = v0;
                            float pref = v0;
                            for (int k = 1; k < len - 1; ++k) {
                                const int e = s + k;
                                const float ve = post_f32[columns[e]] - c_f32[e];
                                v_row[k] = ve;
                                c_f32[e] = pref;
                                pref = boxplus_f32(pref, ve);
                            }
                            const int e_last = t - 1;
                            const int col_last = columns[e_last];
                            const float v_last = post_f32[col_last] - c_f32[e_last];
                            const float sgn = target[r] ? -1.0f : 1.0f;
                            const float nc_last = pref * sgn;
                            c_f32[e_last] = nc_last;
                            update_post_f32(col_last, v_last + nc_last);
                            float suff = v_last;
                            for (int k = len - 2; k > 0; --k) {
                                const int e = s + k;
                                const int col = columns[e];
                                const float nc = boxplus_f32(c_f32[e], suff) * sgn;
                                suff = boxplus_f32(suff, v_row[k]);
                                c_f32[e] = nc;
                                update_post_f32(col, v_row[k] + nc);
                            }
                            const int col_first = columns[s];
                            const float nc_first = suff * sgn;
                            c_f32[s] = nc_first;
                            update_post_f32(col_first, v0 + nc_first);
                        }
                    } else {
                        int sign = target[r];
                        float mn1 = std::numeric_limits<float>::max();
                        float mn2 = std::numeric_limits<float>::max();
                        int min_k = -1;
                        for (int k = 0; k < len; ++k) {
                            const int e = s + k;
                            const float ve = post_f32[columns[e]] - c_f32[e];
                            v_row[k] = ve;
                            sign += (ve <= 0.0f);
                            const float av = std::abs(ve);
                            if (av < mn1) {
                                mn2 = mn1;
                                mn1 = av;
                                min_k = k;
                            } else if (av < mn2) {
                                mn2 = av;
                            }
                        }
                        const float sgn_base = (sign & 1) ? -scale_f : scale_f;
                        for (int k = 0; k < len; ++k) {
                            const int e = s + k;
                            const int col = columns[e];
                            const float ve = v_row[k];
                            const float mag = (k == min_k) ? mn2 : mn1;
                            const float nc = mag * ((ve <= 0.0f) ? -sgn_base : sgn_base);
                            c_f32[e] = nc;
                            update_post_f32(col, ve + nc);
                        }
                    }
                }
            }

            if (early_stop && weight == 0) {
                if (init_weight == 0 && polish_margin <= 0.0f) {
                    float max_diff = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        const float pc = std::clamp(prev_post_zero_f32[static_cast<std::size_t>(j)], -35.0f, 35.0f);
                        const float cc = std::clamp(post_f32[static_cast<std::size_t>(j)], -35.0f, 35.0f);
                        const float df = std::abs(cc - pc);
                        if (df > max_diff) max_diff = df;
                    }
                    if (max_diff < 1e-6f) break;
                } else {
                    if (polish_margin <= 0.0f || polished >= 2 || it >= max_iters) break;
                    bool need_polish = false;
                    for (int j = 0; j < n; ++j) {
                        if (std::abs(post_f32[j]) < polish_margin) {
                            need_polish = true;
                            break;
                        }
                    }
                    if (!need_polish) break;
                    ++polished;
                }
            }

            if (use_min_rw_snapshot) {
                if (weight < min_weight) {
                    min_weight = weight;
                    no_improve = 0;
                    std::memcpy(best_post_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
                } else {
                    if (weight == min_weight && it <= 10) {
                        std::memcpy(best_post_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
                    }
                    ++no_improve;
                }
            } else {
                if (weight < min_weight) {
                    min_weight = weight;
                    no_improve = 0;
                } else {
                    ++no_improve;
                }
            }
            if (stall_limit > 0 && it >= 5 && no_improve >= stall_limit) break;
        }
        int ret_weight = weight;
        if (use_min_rw_snapshot && weight > 0 && min_weight <= m) {
            std::memcpy(post_f32.data(), best_post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
            sum_abs_valid = false;
            ret_weight = min_weight;
        }
        if (sync_double_post) {
            for (int j = 0; j < n; ++j) post[j] = static_cast<double>(post_f32[j]);
        }
        return ret_weight;
    }

    int run_auto(
        bool use_f32,
        const unsigned char* syn_ptr,
        int sum_product,
        int schedule,
        int max_iters,
        double scale,
        bool early_stop,
        int& out_iters,
        bool use_min_rw_snapshot = false,
        int stall_limit = 0,
        float polish_margin = 0.0f
    ) noexcept {
        if (use_f32) {
            return run_f32(
                syn_ptr, sum_product, schedule, max_iters, static_cast<float>(scale),
                early_stop, out_iters, use_min_rw_snapshot, stall_limit, nullptr, true, false, polish_margin
            );
        }
        return run(syn_ptr, sum_product, schedule, max_iters, scale, early_stop, out_iters, use_min_rw_snapshot, stall_limit);
    }

    int run_relay_rescue_f32(
        const unsigned char* syn_ptr,
        int init_rw,
        int max_legs,
        int iters_per_leg,
        int stop_nconv = 2,
        std::uint64_t seed_salt = 0ULL
    ) noexcept {
        ensure_prior_f32();
        if (!last_run_f32) {
            for (int j = 0; j < n; ++j) post_f32[j] = static_cast<float>(post[j]);
        }
        std::memcpy(relay_base_post_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
        std::memcpy(relay_mem_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));

        relay_n_conv = 0;
        int best_rw = init_rw;

        std::uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(m) << 32)
                          ^ static_cast<std::uint64_t>(n) ^ seed_salt;
        for (int r = 0; r < m; ++r) {
            if (syn_ptr[r]) {
                rng ^= (static_cast<std::uint64_t>(r + 1) * 0xBF58476D1CE4E5B9ULL);
                rng = (rng << 13) | (rng >> 51);
            }
        }
        auto next_u01 = [&]() noexcept -> float {
            rng += 0x9E3779B97F4A7C15ULL;
            std::uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
        };

        const int cap_sols = std::min(3, std::max(1, stop_nconv));
        int dup_streak = 0;
        for (int leg = 0; leg < max_legs; ++leg) {
            for (int j = 0; j < n; ++j) {
                const float g = -0.24f + 0.90f * next_u01();
                relay_prior_f32[j] = (1.0f - g) * prior_f32[j] + g * relay_mem_f32[j];
            }
            int leg_iters = 0;
            const int rw_leg = run_f32(
                syn_ptr, /*sum_product=*/0, /*schedule=*/1, iters_per_leg,
                0.625f, true, leg_iters, true, /*stall=*/8, relay_prior_f32.data(), false
            );
            if (rw_leg == 0) {
                best_rw = 0;
                // Extract toggled support and check uniqueness
                std::vector<int>& cand = dirty_cols;
                cand.clear();
                for (int j = 0; j < n; ++j) {
                    if (post_f32[j] <= 0.0f) cand.push_back(j);
                }
                bool dup = false;
                for (int s = 0; s < relay_n_conv; ++s) {
                    if (relay_sol_toggles[static_cast<std::size_t>(s)] == cand) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    if (++dup_streak >= 2) break;
                } else {
                    dup_streak = 0;
                    if (relay_n_conv < 3) {
                        double ll = 0.0;
                        for (int j : cand) ll -= prior[j];
                        relay_sol_toggles[static_cast<std::size_t>(relay_n_conv)] = cand;
                        relay_sol_ll[static_cast<std::size_t>(relay_n_conv)] = ll;
                        ++relay_n_conv;
                    }
                }
                // Re-anchor memory to initial post so next leg explores an independent symmetry-broken basin!
                std::memcpy(relay_mem_f32.data(), relay_base_post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
                if (relay_n_conv >= cap_sols) break;
            } else {
                if (rw_leg < best_rw) best_rw = rw_leg;
                if ((leg & 3) == 2) {
                    std::memcpy(relay_mem_f32.data(), relay_base_post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
                } else {
                    std::memcpy(relay_mem_f32.data(), post_f32.data(), static_cast<std::size_t>(n) * sizeof(float));
                }
            }
        }
        return best_rw;
    }

    void build_relay_soft_extrinsic(
        const double* base_p_arr,
        const double* base_l_arr,
        const double* sp_l_chk_arr,
        double l_ext_clip,
        double* out_q,
        double pin_hi = 0.94
    ) noexcept {
        if (relay_n_conv <= 0) {
            for (int j = 0; j < n; ++j) {
                const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, base_l_arr[j] + sp_l_chk_arr[j]));
                out_q[j] = sigmoid_neg_fast(l_tot);
            }
            return;
        }
        double ll_max = relay_sol_ll[0];
        for (int s = 1; s < relay_n_conv; ++s) {
            if (relay_sol_ll[static_cast<std::size_t>(s)] > ll_max) ll_max = relay_sol_ll[static_cast<std::size_t>(s)];
        }
        std::array<double, 3> w{};
        double w_sum = 0.0;
        for (int s = 0; s < relay_n_conv; ++s) {
            w[static_cast<std::size_t>(s)] = std::exp(std::max(-50.0, relay_sol_ll[static_cast<std::size_t>(s)] - ll_max));
            w_sum += w[static_cast<std::size_t>(s)];
        }
        for (int s = 0; s < relay_n_conv; ++s) {
            const float ws = static_cast<float>(w[static_cast<std::size_t>(s)] / w_sum);
            for (int col : relay_sol_toggles[static_cast<std::size_t>(s)]) {
                relay_marginal_f32[col] += ws;
            }
        }
        for (int j = 0; j < n; ++j) {
            const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, base_l_arr[j] + sp_l_chk_arr[j]));
            const double q_sp = sigmoid_neg_fast(l_tot);
            out_q[j] = std::max(base_p_arr[j], 0.25 * q_sp);
        }
        const double span = pin_hi - 0.05;
        for (int s = 0; s < relay_n_conv; ++s) {
            for (int col : relay_sol_toggles[static_cast<std::size_t>(s)]) {
                const float mj = relay_marginal_f32[col];
                if (mj > 0.0f) {
                    const double q_rel = 0.05 + span * static_cast<double>(mj);
                    if (q_rel > out_q[col]) out_q[col] = q_rel;
                    relay_marginal_f32[col] = 0.0f;
                }
            }
        }
    }

    void build_guide(int mode, double beta, double eps0, double clip_hi, double* out_q) noexcept {
        if (mode == 1 || mode == 3) compute_sum_abs();
        const double clip_lo = 1.0 - clip_hi;
        const double l_max = (mode == 3) ? std::log(clip_hi / clip_lo) : 0.0;
        for (int j = 0; j < n; ++j) {
            const double p = prob[j];
            const double lp = prior[j];
            const double lbp = post[j];
            if (mode == 0) {
                const double lg = (1.0 - beta) * lp + beta * lbp;
                out_q[j] = std::min(clip_hi, std::max(clip_lo, sigmoid_neg_fast(lg)));
                continue;
            }
            if (mode == 4) {
                const double ext_c = std::min(8.0, std::max(-8.0, lbp - lp));
                const double lg = lp + beta * ext_c;
                out_q[j] = std::min(clip_hi, std::max(clip_lo, sigmoid_neg_fast(lg)));
                continue;
            }
            const double ext = lbp - lp;
            if (!(beta > 0.0) || !(ext < 0.0)) {
                out_q[j] = p;
                continue;
            }
            const double g_coh = std::min(1.0, std::abs(ext) / (sum_abs[j] + 1e-12));
            if (mode == 1) {
                if (!(ext < -eps0)) { out_q[j] = p; continue; }
                const double lg = (1.0 - beta) * lp + beta * lbp;
                out_q[j] = std::min(clip_hi, std::max(std::min(clip_lo, p), sigmoid_neg_fast(lg)));
            } else {
                // mode == 3 (B3: direct extrinsic check-coherence damping)
                const double ce = g_coh * ext;
                if (!(ce < -eps0)) { out_q[j] = p; continue; }
                const double lg = std::max(-l_max, lp + beta * ce);
                out_q[j] = std::min(clip_hi, std::max(std::min(clip_lo, p), sigmoid_neg_fast(lg)));
            }
        }
    }
};

struct CoupledEngine {
    std::mutex mutex;
    FastBP bp_A;
    FastBP bp_B;
    int m_A = 0, n_A = 0;
    int m_B = 0, n_B = 0;
    bool a_base_all_positive = true, a_helper_zero_all_positive = true, b_base_all_positive = true;
    std::vector<int> empty_target_rows;
    std::vector<double> priors_A_base, l_prior_A_base, base_no_c_A, base_tog_lo_A;
    std::vector<double> priors_B_base, l_prior_B_base;

    // CSR-grouped B -> A mechanism arrays (stably sorted by acol for exact 0-ULP register reduction!)
    std::vector<int> ca_starts, ca_bcol, coupled_cols_A;
    std::vector<double> ca_p, ca_eb1, ca_eb0;

    // CSR-grouped A -> B mechanism arrays (stably sorted by bcol for exact 0-ULP register reduction!)
    std::vector<int> cb_starts, cb_acol, coupled_cols_B;
    std::vector<double> cb_p, cb_ea1, cb_ea0;

    // Precomputed zero-sB / zero-sA conditional priors and scratch buffers
    std::vector<double> pa_given_sb_zero, l_prior_A_sb_zero, no_c_sb_zero, tog_lo_sb_zero;
    std::vector<double> pb_given_sa_zero, l_prior_B_sa_zero;
    std::vector<float> l_prior_A_base_f32, l_prior_B_base_f32, l_prior_A_sb_zero_f32, l_prior_B_sa_zero_f32;
    std::vector<double> qa_scratch, qb_scratch, pb_scratch, pa_scratch, qa_guide_scratch, qa_guide_alt_scratch;
    std::vector<double> qb_guide_scratch, qb_vit_scratch, pa_vit_scratch;
    std::vector<unsigned char> vit_b_mark;
    bool b_used_base = false;
    std::vector<double> l_chk_a_scratch, l_chk_b_scratch, pb_cond_scratch;
    std::vector<double> no_c_scratch, tog_lo_scratch, g_no_c_scratch, g_tog_lo_scratch;
    std::vector<double> g_no_c_alt_scratch, g_tog_lo_alt_scratch;
    double base_ll_A_zero = 0.0;

    // Lazily cached per-original-column LogicalMask for zero-allocation C++ Stage-0 readout
    std::vector<LogicalMask> orig_logical_masks;
    bool orig_logical_ready = false;

    void init_csr_maps(
        const std::vector<int>& am_acol, const std::vector<int>& am_bcol,
        const std::vector<double>& am_p, const std::vector<double>& am_p_eb1, const std::vector<double>& am_p_eb0,
        const std::vector<int>& bm_bcol, const std::vector<int>& bm_acol,
        const std::vector<double>& bm_p, const std::vector<double>& bm_p_ea1, const std::vector<double>& bm_p_ea0
    ) {
        const std::size_t nma = am_p.size();
        ca_starts.assign(static_cast<std::size_t>(n_A + 1), 0);
        for (std::size_t i = 0; i < nma; ++i) ++ca_starts[static_cast<std::size_t>(am_acol[i] + 1)];
        for (int j = 0; j < n_A; ++j) ca_starts[static_cast<std::size_t>(j + 1)] += ca_starts[static_cast<std::size_t>(j)];
        auto next_a = ca_starts;
        ca_bcol.resize(nma); ca_p.resize(nma); ca_eb1.resize(nma); ca_eb0.resize(nma);
        for (std::size_t i = 0; i < nma; ++i) {
            const auto dst = static_cast<std::size_t>(next_a[static_cast<std::size_t>(am_acol[i])]++);
            ca_bcol[dst] = am_bcol[i];
            ca_p[dst] = am_p[i];
            ca_eb1[dst] = am_p_eb1[i];
            ca_eb0[dst] = am_p_eb0[i];
        }
        coupled_cols_A.clear();
        for (int j = 0; j < n_A; ++j) {
            bool has_c = false;
            for (int k = ca_starts[static_cast<std::size_t>(j)]; k < ca_starts[static_cast<std::size_t>(j + 1)]; ++k) {
                if (ca_bcol[static_cast<std::size_t>(k)] >= 0) { has_c = true; break; }
            }
            if (has_c) coupled_cols_A.push_back(j);
        }

        const std::size_t nmb = bm_p.size();
        cb_starts.assign(static_cast<std::size_t>(n_B + 1), 0);
        for (std::size_t i = 0; i < nmb; ++i) ++cb_starts[static_cast<std::size_t>(bm_bcol[i] + 1)];
        for (int j = 0; j < n_B; ++j) cb_starts[static_cast<std::size_t>(j + 1)] += cb_starts[static_cast<std::size_t>(j)];
        auto next_b = cb_starts;
        cb_acol.resize(nmb); cb_p.resize(nmb); cb_ea1.resize(nmb); cb_ea0.resize(nmb);
        for (std::size_t i = 0; i < nmb; ++i) {
            const auto dst = static_cast<std::size_t>(next_b[static_cast<std::size_t>(bm_bcol[i])]++);
            cb_acol[dst] = bm_acol[i];
            cb_p[dst] = bm_p[i];
            cb_ea1[dst] = bm_p_ea1[i];
            cb_ea0[dst] = bm_p_ea0[i];
        }
        coupled_cols_B.clear();
        for (int j = 0; j < n_B; ++j) {
            bool has_c = false;
            for (int k = cb_starts[static_cast<std::size_t>(j)]; k < cb_starts[static_cast<std::size_t>(j + 1)]; ++k) {
                if (cb_acol[static_cast<std::size_t>(k)] >= 0) { has_c = true; break; }
            }
            if (has_c) coupled_cols_B.push_back(j);
        }
    }

    void map_b_to_a_full(const double* qb, double* out_pa) const noexcept {
        for (int j = 0; j < n_A; ++j) {
            double odd = 0.0;
            const int s = ca_starts[static_cast<std::size_t>(j)];
            const int t = ca_starts[static_cast<std::size_t>(j + 1)];
            for (int k = s; k < t; ++k) {
                const int bc = ca_bcol[static_cast<std::size_t>(k)];
                double pm = ca_p[static_cast<std::size_t>(k)];
                if (bc >= 0) {
                    const double q = qb[bc];
                    pm = q * ca_eb1[static_cast<std::size_t>(k)] + (1.0 - q) * ca_eb0[static_cast<std::size_t>(k)];
                }
                odd += (1.0 - 2.0 * odd) * pm;
            }
            out_pa[j] = odd;
        }
    }

    void map_a_to_b_full(const double* qa, double* out_pb) const noexcept {
        for (int j = 0; j < n_B; ++j) {
            double odd = 0.0;
            const int s = cb_starts[static_cast<std::size_t>(j)];
            const int t = cb_starts[static_cast<std::size_t>(j + 1)];
            for (int k = s; k < t; ++k) {
                const int ac = cb_acol[static_cast<std::size_t>(k)];
                double pm = cb_p[static_cast<std::size_t>(k)];
                if (ac >= 0) {
                    const double q = qa[ac];
                    pm = q * cb_ea1[static_cast<std::size_t>(k)] + (1.0 - q) * cb_ea0[static_cast<std::size_t>(k)];
                }
                odd += (1.0 - 2.0 * odd) * pm;
            }
            out_pb[j] = odd;
        }
    }

    void map_b_to_a(const double* qb, double* out_pa) const noexcept {
        std::memcpy(out_pa, pa_given_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
        for (int j : coupled_cols_A) {
            double odd = 0.0;
            const int s = ca_starts[static_cast<std::size_t>(j)];
            const int t = ca_starts[static_cast<std::size_t>(j + 1)];
            for (int k = s; k < t; ++k) {
                const int bc = ca_bcol[static_cast<std::size_t>(k)];
                double pm = ca_p[static_cast<std::size_t>(k)];
                if (bc >= 0) {
                    const double q = qb[bc];
                    pm = q * ca_eb1[static_cast<std::size_t>(k)] + (1.0 - q) * ca_eb0[static_cast<std::size_t>(k)];
                }
                odd += (1.0 - 2.0 * odd) * pm;
            }
            out_pa[j] = odd;
        }
    }

    void map_a_to_b(const double* qa, double* out_pb) const noexcept {
        std::memcpy(out_pb, pb_given_sa_zero.data(), static_cast<std::size_t>(n_B) * sizeof(double));
        for (int j : coupled_cols_B) {
            double odd = 0.0;
            const int s = cb_starts[static_cast<std::size_t>(j)];
            const int t = cb_starts[static_cast<std::size_t>(j + 1)];
            for (int k = s; k < t; ++k) {
                const int ac = cb_acol[static_cast<std::size_t>(k)];
                double pm = cb_p[static_cast<std::size_t>(k)];
                if (ac >= 0) {
                    const double q = qa[ac];
                    pm = q * cb_ea1[static_cast<std::size_t>(k)] + (1.0 - q) * cb_ea0[static_cast<std::size_t>(k)];
                }
                odd += (1.0 - 2.0 * odd) * pm;
            }
            out_pb[j] = odd;
        }
    }

    void ensure_orig_logical(const NativeModel& model) {
        if (orig_logical_ready) return;
        orig_logical_masks.assign(static_cast<std::size_t>(n_A), LogicalMask{});
        for (const auto& col : model.columns) {
            if (col.original_column_index >= 0 && col.original_column_index < n_A) {
                orig_logical_masks[static_cast<std::size_t>(col.original_column_index)] = col.toggle_logical;
            }
        }
        orig_logical_ready = true;
    }

    int infer_pa_internal(
        const unsigned char* sa_ptr,
        const unsigned char* sb_ptr,
        int two_way,
        int iters_a,
        int iters_b,
        int sum_prod_b,
        double l_ext_clip,
        int stall_limit_b,
        double* out_pa,
        double* out_qb,
        double* out_pb,
        int& b_iters,
        int& a0_rw,
        int& a0_iters,
        bool& sb_is_zero
    ) noexcept {
        b_iters = 0; a0_rw = 0; a0_iters = 0;
        sb_is_zero = true;
        for (int r = 0; r < m_B; ++r) {
            if (sb_ptr[r]) { sb_is_zero = false; break; }
        }
        if (sb_is_zero) {
            std::memcpy(out_pa, pa_given_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            if (out_qb) std::memset(out_qb, 0, static_cast<std::size_t>(n_B) * sizeof(double));
            if (out_pb) std::memcpy(out_pb, priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
            return 0;
        }
        b_used_base = false;
        double* qb_dst = out_qb ? out_qb : qb_scratch.data();
        double* pb_dst = out_pb ? out_pb : pb_scratch.data();
        int b_rw = 0;
        if (two_way && iters_a > 0) {
            bp_A.set_priors_precomputed(priors_A_base.data(), l_prior_A_base.data(), 1);
            a0_rw = bp_A.run(sa_ptr, 1, 1, iters_a, 0.625, true, a0_iters, true, stall_limit_b);
            bp_A.build_guide(4, (a0_rw == 0) ? 0.85 : 0.50, 0.0, 1.0 - 1e-5, qa_scratch.data());
            map_a_to_b(qa_scratch.data(), pb_dst);
            if (out_pb) {
                std::memcpy(pb_scratch.data(), pb_dst, static_cast<std::size_t>(n_B) * sizeof(double));
            }
            bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_dst, coupled_cols_B, 2);
            b_rw = bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters, true, stall_limit_b);
            for (int j = 0; j < n_B; ++j) {
                l_chk_b_scratch[j] = bp_B.post[j] - bp_B.prior[j];
            }
            if (b_rw > 0) {
                int b_iters_1 = 0;
                bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1);
                const int rw1 = bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters_1, true, 0);
                if (rw1 < b_rw) {
                    b_rw = rw1;
                    b_used_base = true;
                    b_iters += b_iters_1;
                    std::memcpy(pb_scratch.data(), priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
                    if (out_pb) {
                        std::memcpy(out_pb, priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
                    }
                    for (int j = 0; j < n_B; ++j) {
                        l_chk_b_scratch[j] = bp_B.post[j] - bp_B.prior[j];
                    }
                } else {
                    b_iters += b_iters_1;
                }
            }
            for (int j = 0; j < n_B; ++j) {
                const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk_b_scratch[j]));
                qb_dst[j] = sigmoid_neg_fast(l_tot);
            }
            if (out_qb) {
                std::memcpy(qb_scratch.data(), qb_dst, static_cast<std::size_t>(n_B) * sizeof(double));
            }
        } else {
            b_used_base = true;
            std::memcpy(pb_scratch.data(), priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
            if (out_pb) std::memcpy(out_pb, priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
            bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1);
            b_rw = bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters, (two_way < 0), stall_limit_b);
            for (int j = 0; j < n_B; ++j) {
                const double l_chk = bp_B.post[j] - bp_B.prior[j];
                const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk));
                qb_dst[j] = sigmoid_neg_fast(l_tot);
            }
            if (out_qb) {
                std::memcpy(qb_scratch.data(), qb_dst, static_cast<std::size_t>(n_B) * sizeof(double));
            }
        }
        map_b_to_a(qb_dst, out_pa);
        return b_rw;
    }

    int infer_pa_after_a0(
        const unsigned char* sb_ptr,
        int a0_rw,
        int iters_b,
        double l_ext_clip,
        int stall_limit_b,
        double* out_pa,
        bool& sb_is_zero
    ) noexcept {
        b_used_base = false;
        sb_is_zero = true;
        for (int r = 0; r < m_B; ++r) {
            if (sb_ptr[r]) { sb_is_zero = false; break; }
        }
        if (sb_is_zero) {
            std::memcpy(out_pa, pa_given_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            return 0;
        }
        bp_A.build_guide(4, (a0_rw == 0) ? 0.85 : 0.50, 0.0, 1.0 - 1e-5, qa_scratch.data());
        map_a_to_b(qa_scratch.data(), pb_scratch.data());
        bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_scratch.data(), coupled_cols_B, 2);
        int b_iters = 0;
        int b_rw = bp_B.run(sb_ptr, 1, 1, iters_b, 0.625, true, b_iters, true, stall_limit_b);
        for (int j = 0; j < n_B; ++j) {
            l_chk_b_scratch[j] = bp_B.post[j] - bp_B.prior[j];
        }
        if (b_rw > 0) {
            int b_iters_1 = 0;
            bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1);
            const int rw1 = bp_B.run(sb_ptr, 1, 1, iters_b, 0.625, true, b_iters_1, true, 0);
            if (rw1 < b_rw) {
                b_rw = rw1;
                b_used_base = true;
                std::memcpy(pb_scratch.data(), priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
                for (int j = 0; j < n_B; ++j) {
                    l_chk_b_scratch[j] = bp_B.post[j] - bp_B.prior[j];
                }
            }
        }
        for (int j = 0; j < n_B; ++j) {
            const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk_b_scratch[j]));
            qb_scratch[j] = sigmoid_neg_fast(l_tot);
        }
        map_b_to_a(qb_scratch.data(), out_pa);
        return b_rw;
    }

    int refine_pa_with_feedback(
        const unsigned char* sa_ptr,
        const unsigned char* sb_ptr,
        bool sb_is_zero,
        int iters_b,
        double l_ext_clip,
        int stall_limit_b,
        bool use_f32,
        int rescue_flags,
        int relay_legs,
        double* inout_pa,
        int cur_b_rw
    ) noexcept {
        if (sb_is_zero) return 0;
        int b_rw = cur_b_rw;
        const float* lf_a_sb0 = use_f32 ? l_prior_A_sb_zero_f32.data() : nullptr;
        const float* lf_b_sa0 = use_f32 ? l_prior_B_sa_zero_f32.data() : nullptr;
        const int max_exchange_rounds = (rescue_flags & 8) ? 2 : 1;
        for (int tr = 0; tr < max_exchange_rounds; ++tr) {
            bp_A.set_priors_subset(pa_given_sb_zero.data(), l_prior_A_sb_zero.data(), inout_pa, coupled_cols_A, 2, lf_a_sb0);
            int a1_iters = 0;
            const int a1_rw = bp_A.run_auto(use_f32, sa_ptr, 1, 1, 12, 0.625, true, a1_iters, true, 0);
            // Pure echo-free extrinsic check log-odds: subtract incoming B->A prior, add ONLY l_prior_A_base!
            const double beta_a = (a1_rw == 0) ? 0.85 : 0.50;
            for (int j : coupled_cols_A) {
                const double ext_a = std::min(8.0, std::max(-8.0, bp_A.post[j] - bp_A.prior[j]));
                const double lg_a = l_prior_A_base[j] + beta_a * ext_a;
                qa_scratch[j] = std::min(1.0 - 1e-5, std::max(1e-5, sigmoid_neg_fast(lg_a)));
            }
            if ((rescue_flags & 32) && a1_rw > 0) {
                for (int j = 0; j < n_A; ++j) l_chk_a_scratch[j] = bp_A.post[j] - bp_A.prior[j];
                bp_A.set_priors_precomputed(priors_A_base.data(), l_prior_A_base.data(), 1, true, l_prior_A_base_f32.data());
                const int rw_ra1 = bp_A.run_relay_rescue_f32(sa_ptr, a1_rw, relay_legs, 24, 3, 0xA1A1ULL + static_cast<std::uint64_t>(tr));
                if (rw_ra1 == 0 && bp_A.relay_n_conv > 0) {
                    bp_A.build_relay_soft_extrinsic(
                        priors_A_base.data(), l_prior_A_base.data(), l_chk_a_scratch.data(),
                        8.0, qa_scratch.data(), 0.90
                    );
                }
            }

            map_a_to_b(qa_scratch.data(), pb_scratch.data());
            bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_scratch.data(), coupled_cols_B, 2, lf_b_sa0);
            int b1_iters = 0;
            int b1_rw = bp_B.run_auto(use_f32, sb_ptr, 1, 1, iters_b, 0.625, true, b1_iters, true, stall_limit_b);
            if ((rescue_flags & 1) && b1_rw > 0) {
                for (int j = 0; j < n_B; ++j) l_chk_b_scratch[j] = bp_B.post[j] - bp_B.prior[j];
                const int rw_rb1 = bp_B.run_relay_rescue_f32(sb_ptr, b1_rw, relay_legs, 24, 3, 0xB1B1ULL + static_cast<std::uint64_t>(tr));
                if (rw_rb1 == 0 && bp_B.relay_n_conv > 0) {
                    b1_rw = 0;
                    bp_B.build_relay_soft_extrinsic(
                        priors_B_base.data(), l_prior_B_base.data(), l_chk_b_scratch.data(),
                        l_ext_clip, qb_scratch.data(), 0.90
                    );
                } else {
                    for (int bc : coupled_cols_B) {
                        const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[bc] + l_chk_b_scratch[bc]));
                        qb_scratch[bc] = sigmoid_neg_fast(l_tot);
                    }
                }
            } else {
                for (int bc : coupled_cols_B) {
                    const double l_chk = bp_B.post[bc] - bp_B.prior[bc];
                    const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[bc] + l_chk));
                    qb_scratch[bc] = sigmoid_neg_fast(l_tot);
                }
            }
            b_rw = b1_rw;
            map_b_to_a(qb_scratch.data(), inout_pa);
            if (a1_rw == 0 && b1_rw == 0) break;
        }
        return b_rw;
    }

    int infer_pa_with_rescue(
        const unsigned char* sa_ptr,
        const unsigned char* sb_ptr,
        int two_way,
        int iters_a,
        int iters_b,
        int sum_prod_b,
        double l_ext_clip,
        int stall_limit_b,
        bool use_f32,
        int rescue_flags,
        int relay_legs,
        bool a0_already_run,
        bool a0_f32_on_base,
        int pre_a0_rw,
        double* out_pa,
        bool& sb_is_zero,
        int& out_orig_a0_rw,
        int& out_orig_b_rw
    ) noexcept {
        out_orig_a0_rw = pre_a0_rw;
        out_orig_b_rw = 0;
        sb_is_zero = true;
        for (int r = 0; r < m_B; ++r) {
            if (sb_ptr[r]) { sb_is_zero = false; break; }
        }
        if (sb_is_zero) {
            std::memcpy(out_pa, pa_given_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            return 0;
        }

        const float* lf_a_base = use_f32 ? l_prior_A_base_f32.data() : nullptr;
        const float* lf_b_base = use_f32 ? l_prior_B_base_f32.data() : nullptr;
        const float* lf_b_sa0 = use_f32 ? l_prior_B_sa_zero_f32.data() : nullptr;

        int b_iters = 0, a0_iters = 0;
        int a0_rw = pre_a0_rw;
        int b_rw = 0;

        if (two_way && iters_a > 0) {
            if (!a0_already_run) {
                if (use_f32) {
                    a0_rw = bp_A.run_f32(sa_ptr, 1, 1, iters_a, 0.625f, true, a0_iters, true, stall_limit_b, l_prior_A_base_f32.data(), false, true);
                    a0_f32_on_base = true;
                } else {
                    bp_A.set_priors_precomputed(priors_A_base.data(), l_prior_A_base.data(), 1);
                    a0_rw = bp_A.run(sa_ptr, 1, 1, iters_a, 0.625, true, a0_iters, true, stall_limit_b);
                }
            }
            if ((rescue_flags & 32) && a0_rw > 0) {
                if (a0_f32_on_base) {
                    for (int j = 0; j < n_A; ++j) l_chk_a_scratch[j] = static_cast<double>(bp_A.post_f32[j]) - l_prior_A_base[j];
                    bp_A.set_priors_precomputed(priors_A_base.data(), l_prior_A_base.data(), 1, true, lf_a_base);
                } else {
                    for (int j = 0; j < n_A; ++j) l_chk_a_scratch[j] = bp_A.post[j] - bp_A.prior[j];
                }
                const int rw_ra = bp_A.run_relay_rescue_f32(sa_ptr, a0_rw, relay_legs, 24, 2, 0xA0A0ULL);
                if (rw_ra == 0 && bp_A.relay_n_conv > 0) {
                    bp_A.build_relay_soft_extrinsic(
                        priors_A_base.data(), l_prior_A_base.data(), l_chk_a_scratch.data(),
                        8.0, qa_scratch.data(), 0.90
                    );
                } else {
                    const double beta0 = 0.50;
                    for (int ac : coupled_cols_A) {
                        const double ext_c = std::min(8.0, std::max(-8.0, l_chk_a_scratch[ac]));
                        qa_scratch[ac] = std::min(1.0 - 1e-5, std::max(1e-5, sigmoid_neg_fast(l_prior_A_base[ac] + beta0 * ext_c)));
                    }
                }
            } else if (a0_f32_on_base) {
                const double beta0 = (a0_rw == 0) ? 0.85 : 0.50;
                for (int ac : coupled_cols_A) {
                    const double lbp = static_cast<double>(bp_A.post_f32[ac]);
                    const double lp = l_prior_A_base[ac];
                    const double ext_c = std::min(8.0, std::max(-8.0, lbp - lp));
                    qa_scratch[ac] = std::min(1.0 - 1e-5, std::max(1e-5, sigmoid_neg_fast(lp + beta0 * ext_c)));
                }
            } else {
                const double beta0 = (a0_rw == 0) ? 0.85 : 0.50;
                for (int ac : coupled_cols_A) {
                    const double lbp = bp_A.post[ac];
                    const double lp = bp_A.prior[ac];
                    const double ext_c = std::min(8.0, std::max(-8.0, lbp - lp));
                    qa_scratch[ac] = std::min(1.0 - 1e-5, std::max(1e-5, sigmoid_neg_fast(lp + beta0 * ext_c)));
                }
            }
            map_a_to_b(qa_scratch.data(), pb_scratch.data());
            bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_scratch.data(), coupled_cols_B, 2, lf_b_sa0);
            if (use_f32) {
                b_rw = bp_B.run_f32(sb_ptr, sum_prod_b, 1, iters_b, 0.625f, true, b_iters, true, stall_limit_b, nullptr, false);
            } else {
                b_rw = bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters, true, stall_limit_b);
            }

            if (b_rw == 0) {
                // Fast happy path (99%+ of shots): compute qb_scratch ONLY on coupled_cols_B!
                if (use_f32) {
                    for (int bc : coupled_cols_B) {
                        const double l_chk = static_cast<double>(bp_B.post_f32[bc]) - bp_B.prior[bc];
                        const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[bc] + l_chk));
                        qb_scratch[bc] = sigmoid_neg_fast(l_tot);
                    }
                } else {
                    for (int bc : coupled_cols_B) {
                        const double l_chk = bp_B.post[bc] - bp_B.prior[bc];
                        const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[bc] + l_chk));
                        qb_scratch[bc] = sigmoid_neg_fast(l_tot);
                    }
                }
            } else {
                b_used_base = false;
                for (int j = 0; j < n_B; ++j) {
                    const double pst = use_f32 ? static_cast<double>(bp_B.post_f32[j]) : bp_B.post[j];
                    l_chk_b_scratch[j] = pst - bp_B.prior[j];
                }
                bool used_base_b = false;
                {
                    int b_iters_1 = 0;
                    bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1, true, lf_b_base);
                    const int rw1 = use_f32
                        ? bp_B.run_f32(sb_ptr, sum_prod_b, 1, iters_b, 0.625f, true, b_iters_1, true, 0, nullptr, false)
                        : bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters_1, true, 0);
                    if (rw1 < b_rw) {
                        b_rw = rw1;
                        used_base_b = true;
                        b_used_base = true;
                        for (int j = 0; j < n_B; ++j) {
                            const double pst = use_f32 ? static_cast<double>(bp_B.post_f32[j]) : bp_B.post[j];
                            l_chk_b_scratch[j] = pst - bp_B.prior[j];
                        }
                    }
                }
                out_orig_b_rw = b_rw;
                if ((rescue_flags & 1) && b_rw > 0) {
                    if (a0_rw == 0 && used_base_b) {
                        map_a_to_b(qa_scratch.data(), pb_scratch.data());
                        bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_scratch.data(), coupled_cols_B, 2, lf_b_sa0);
                    } else if (a0_rw > 0 && !used_base_b) {
                        bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1, true, lf_b_base);
                    }
                    const int rw_rb = bp_B.run_relay_rescue_f32(sb_ptr, b_rw, relay_legs, 24, 3, 0xB0B0ULL);
                    if (rw_rb == 0 && bp_B.relay_n_conv > 0) {
                        b_rw = 0;
                        bp_B.build_relay_soft_extrinsic(
                            priors_B_base.data(), l_prior_B_base.data(), l_chk_b_scratch.data(),
                            l_ext_clip, qb_scratch.data(), 0.90
                        );
                    } else {
                        for (int j = 0; j < n_B; ++j) {
                            const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk_b_scratch[j]));
                            qb_scratch[j] = sigmoid_neg_fast(l_tot);
                        }
                    }
                } else {
                    for (int j = 0; j < n_B; ++j) {
                        const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk_b_scratch[j]));
                        qb_scratch[j] = sigmoid_neg_fast(l_tot);
                    }
                }
                if (b_used_base) {
                    std::memcpy(pb_scratch.data(), priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
                }
            }
            out_orig_a0_rw = a0_rw;
            map_b_to_a(qb_scratch.data(), out_pa);

            if ((rescue_flags & 2) && (out_orig_a0_rw > 0 || out_orig_b_rw > 0)) {
                b_rw = refine_pa_with_feedback(
                    sa_ptr, sb_ptr, sb_is_zero, iters_b, l_ext_clip, stall_limit_b,
                    use_f32, rescue_flags, relay_legs, out_pa, b_rw
                );
            }
            return b_rw;
        }

        // One-way B -> A
        b_used_base = true;
        std::memcpy(pb_scratch.data(), priors_B_base.data(), static_cast<std::size_t>(n_B) * sizeof(double));
        bp_B.set_priors_precomputed(priors_B_base.data(), l_prior_B_base.data(), 1, true, lf_b_base);
        b_rw = use_f32
            ? bp_B.run_f32(sb_ptr, sum_prod_b, 1, iters_b, 0.625f, true, b_iters, (two_way < 0), stall_limit_b, nullptr, false)
            : bp_B.run(sb_ptr, sum_prod_b, 1, iters_b, 0.625, true, b_iters, (two_way < 0), stall_limit_b);
        out_orig_b_rw = b_rw;
        if ((rescue_flags & 1) && b_rw > 0) {
            for (int j = 0; j < n_B; ++j) {
                const double pst = use_f32 ? static_cast<double>(bp_B.post_f32[j]) : bp_B.post[j];
                l_chk_b_scratch[j] = pst - bp_B.prior[j];
            }
            const int rw_rb = bp_B.run_relay_rescue_f32(sb_ptr, b_rw, relay_legs, 24, 3, 0xB001ULL);
            if (rw_rb == 0 && bp_B.relay_n_conv > 0) {
                b_rw = 0;
                bp_B.build_relay_soft_extrinsic(
                    priors_B_base.data(), l_prior_B_base.data(), l_chk_b_scratch.data(),
                    l_ext_clip, qb_scratch.data(), 0.90
                );
            } else {
                for (int j = 0; j < n_B; ++j) {
                    const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk_b_scratch[j]));
                    qb_scratch[j] = sigmoid_neg_fast(l_tot);
                }
            }
        } else if (b_rw > 0) {
            for (int j = 0; j < n_B; ++j) {
                const double pst = use_f32 ? static_cast<double>(bp_B.post_f32[j]) : bp_B.post[j];
                const double l_chk = pst - bp_B.prior[j];
                const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[j] + l_chk));
                qb_scratch[j] = sigmoid_neg_fast(l_tot);
            }
        } else {
            for (int bc : coupled_cols_B) {
                const double pst = use_f32 ? static_cast<double>(bp_B.post_f32[bc]) : bp_B.post[bc];
                const double l_chk = pst - bp_B.prior[bc];
                const double l_tot = std::min(l_ext_clip, std::max(-l_ext_clip, l_prior_B_base[bc] + l_chk));
                qb_scratch[bc] = sigmoid_neg_fast(l_tot);
            }
        }
        map_b_to_a(qb_scratch.data(), out_pa);
        return b_rw;
    }

    double score_joint_chain_coset(
        const unsigned char* sb_ptr,
        bool sb_is_zero,
        const std::vector<int>& toggles_A,
        int relay_legs,
        bool& out_valid
    ) noexcept {
        // Exact log P_A^base(e_A^*)
        double ll_A = base_ll_A_zero;
        for (int col : toggles_A) {
            if (col >= 0 && col < n_A) ll_A += base_tog_lo_A[static_cast<std::size_t>(col)];
        }
        // Build deterministic indicator qa in qa_scratch, map to exact conditional P_B(. | e_A^*), then restore 0s
        std::memset(qa_scratch.data(), 0, static_cast<std::size_t>(n_A) * sizeof(double));
        for (int col : toggles_A) {
            if (col >= 0 && col < n_A) qa_scratch[static_cast<std::size_t>(col)] = 1.0;
        }
        map_a_to_b(qa_scratch.data(), pb_cond_scratch.data());
        for (int col : toggles_A) {
            if (col >= 0 && col < n_A) qa_scratch[static_cast<std::size_t>(col)] = 0.0;
        }

        double ll_B_zero = 0.0;
        for (int k = 0; k < n_B; ++k) {
            ll_B_zero += std::log1p(-pb_cond_scratch[static_cast<std::size_t>(k)]);
        }
        if (sb_is_zero) {
            out_valid = true;
            return ll_A + ll_B_zero;
        }

        bp_B.set_priors_subset(pb_given_sa_zero.data(), l_prior_B_sa_zero.data(), pb_cond_scratch.data(), coupled_cols_B, 2);
        int b_it = 0;
        const int rw_b = bp_B.run_f32(sb_ptr, 1, 1, 25, 0.625f, true, b_it, true, 0, nullptr, false);
        if (rw_b == 0) {
            double ll_B = ll_B_zero;
            for (int k = 0; k < n_B; ++k) {
                if (bp_B.post_f32[static_cast<std::size_t>(k)] <= 0.0f) {
                    const double pbk = pb_cond_scratch[static_cast<std::size_t>(k)];
                    ll_B += std::log(pbk) - std::log1p(-pbk);
                }
            }
            out_valid = true;
            return ll_A + ll_B;
        }

        const int rw_rel = bp_B.run_relay_rescue_f32(sb_ptr, rw_b, std::max(relay_legs, 8), 28, 3, 0xC05E7ULL);
        if (rw_rel == 0 && bp_B.relay_n_conv > 0) {
            double best_ll_B = -std::numeric_limits<double>::infinity();
            for (int s = 0; s < bp_B.relay_n_conv; ++s) {
                double ll_s = ll_B_zero;
                for (int k : bp_B.relay_sol_toggles[static_cast<std::size_t>(s)]) {
                    const double pbk = pb_cond_scratch[static_cast<std::size_t>(k)];
                    ll_s += std::log(pbk) - std::log1p(-pbk);
                }
                if (ll_s > best_ll_B) best_ll_B = ll_s;
            }
            // Sum multi-leg Boltzmann entropy if multiple distinct B solutions exist!
            double b_sum = 0.0;
            for (int s = 0; s < bp_B.relay_n_conv; ++s) {
                double ll_s = ll_B_zero;
                for (int k : bp_B.relay_sol_toggles[static_cast<std::size_t>(s)]) {
                    const double pbk = pb_cond_scratch[static_cast<std::size_t>(k)];
                    ll_s += std::log(pbk) - std::log1p(-pbk);
                }
                b_sum += std::exp(std::max(-50.0, ll_s - best_ll_B));
            }
            out_valid = true;
            return ll_A + best_ll_B + std::log(std::max(1.0, b_sum));
        }

        out_valid = false;
        return -std::numeric_limits<double>::infinity();
    }

    void prepare_column_log_weights(const double* phys_pa, bool is_base_pa, bool is_sb_zero_pa, const double* guide_qa, double gamma) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        if (is_base_pa) {
            std::memcpy(no_c_scratch.data(), base_no_c_A.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            std::memcpy(tog_lo_scratch.data(), base_tog_lo_A.data(), static_cast<std::size_t>(n_A) * sizeof(double));
        } else if (is_sb_zero_pa) {
            std::memcpy(no_c_scratch.data(), no_c_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            std::memcpy(tog_lo_scratch.data(), tog_lo_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
        } else {
            std::memcpy(no_c_scratch.data(), no_c_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            std::memcpy(tog_lo_scratch.data(), tog_lo_sb_zero.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            for (int j : coupled_cols_A) {
                const double p_phys = phys_pa[j];
                const double nc = std::log1p(-p_phys);
                no_c_scratch[j] = nc;
                tog_lo_scratch[j] = std::log(p_phys) - nc;
            }
        }
        if (gamma == 0.0) {
            std::memcpy(g_no_c_scratch.data(), no_c_scratch.data(), static_cast<std::size_t>(n_A) * sizeof(double));
            std::memcpy(g_tog_lo_scratch.data(), tog_lo_scratch.data(), static_cast<std::size_t>(n_A) * sizeof(double));
        } else {
            for (int j = 0; j < n_A; ++j) {
                compute_guided_column_weights(
                    no_c_scratch[j], tog_lo_scratch[j], guide_qa[j], gamma,
                    g_no_c_scratch[j], g_tog_lo_scratch[j]
                );
            }
        }
    }
};

CoupledEngine* coupled_from_capsule(PyObject* cap) {
    auto* ptr = static_cast<CoupledEngine*>(PyCapsule_GetPointer(cap, "corr_coupled_bp_engine"));
    if (!ptr) throw std::runtime_error("Invalid CoupledEngine capsule");
    return ptr;
}

void coupled_destructor(PyObject* cap) {
    delete static_cast<CoupledEngine*>(PyCapsule_GetPointer(cap, "corr_coupled_bp_engine"));
}

void parse_int32_vec(PyObject* obj, std::vector<int>& out, const char* label) {
    Py_buffer b{};
    if (PyObject_GetBuffer(obj, &b, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
        if (b.ndim == 1 && b.itemsize == sizeof(int) && b.format != nullptr && (std::strcmp(b.format, "i") == 0 || std::strcmp(b.format, "l") == 0)) {
            const auto n = static_cast<std::size_t>(b.shape[0]);
            out.resize(n);
            if (n > 0) std::memcpy(out.data(), b.buf, n * sizeof(int));
            PyBuffer_Release(&b);
            return;
        }
        PyBuffer_Release(&b);
    }
    PyErr_Clear();
    PyObject* seq = PySequence_Fast(obj, label);
    if (!seq) throw std::runtime_error(std::string(label) + " must be int32 array or sequence");
    const auto n = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq));
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, static_cast<Py_ssize_t>(i))));
    Py_DECREF(seq);
}

void parse_double_vec_any(PyObject* obj, std::vector<double>& out, const char* label) {
    Py_buffer b{};
    if (PyObject_GetBuffer(obj, &b, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0) {
        if (b.ndim == 1 && b.itemsize == sizeof(double) && b.format != nullptr && std::strcmp(b.format, "d") == 0) {
            const auto n = static_cast<std::size_t>(b.shape[0]);
            out.resize(n);
            if (n > 0) std::memcpy(out.data(), b.buf, n * sizeof(double));
            PyBuffer_Release(&b);
            return;
        }
        PyBuffer_Release(&b);
    }
    PyErr_Clear();
    PyObject* seq = PySequence_Fast(obj, label);
    if (!seq) throw std::runtime_error(std::string(label) + " must be float64 array or sequence");
    const auto n = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(seq));
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, static_cast<Py_ssize_t>(i)));
    Py_DECREF(seq);
}

PyObject* make_float64_bytes_or_write_buf(PyObject* out_buf_obj, const double* src, std::size_t n) {
    Py_buffer b{};
    if (PyObject_GetBuffer(out_buf_obj, &b, PyBUF_WRITABLE | PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) {
        throw std::runtime_error("Output buffer must be a writable C-contiguous 1D float64 NumPy array");
    }
    if (b.ndim != 1 || b.itemsize != sizeof(double) || b.format == nullptr || std::strcmp(b.format, "d") != 0
        || static_cast<std::size_t>(b.shape[0]) != n) {
        PyBuffer_Release(&b);
        throw std::runtime_error("Output buffer shape/dtype mismatch");
    }
    std::memcpy(b.buf, src, n * sizeof(double));
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

// ============================================================================
// Python C-API Entry Points
// ============================================================================

PyObject* py_decode_corr_guided(PyObject*, PyObject* args) {
    PyObject *capsule = nullptr, *syndrome_obj = nullptr, *phys_obj = nullptr, *guide_obj = nullptr;
    int k = 0, guide_merge_mode = 0, score_mode = 0;
    double delta = 0.0, alpha = 0.8, gamma = 0.0;
    if (!PyArg_ParseTuple(args, "OOOOidd|dii",
                          &capsule, &syndrome_obj, &phys_obj, &guide_obj,
                          &k, &delta, &alpha, &gamma, &guide_merge_mode, &score_mode)) {
        return nullptr;
    }
    try {
        auto* handle = guided_from_capsule(capsule);
        DoubleSpanOwner phys_span, guide_span;
        phys_span.parse(phys_obj, "phys_probs");
        guide_span.parse(guide_obj, "guide_probs");
        auto syndrome = parse_syndrome_limbs(syndrome_obj, handle->model->n_limbs);

        DecodeResult result;
        double update_s = 0.0;
        std::exception_ptr failure;
        {
            Py_BEGIN_ALLOW_THREADS
            try {
                std::lock_guard<std::mutex> lock(handle->mutex);
                auto& aux = get_or_init_aux(*handle);
                const double t0 = now_seconds();
                update_corr_dense(*handle, aux, phys_span.ptr, phys_span.size, guide_span.ptr, guide_span.size, gamma, false);
                update_s = now_seconds() - t0;
                result = decode_corr_dual_lazy(*handle, aux, syndrome, k, delta, alpha, guide_merge_mode, score_mode);
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);
        PyObject* payload = result_to_dict(result, handle->model->n_logical_limbs);
        if (!payload) return nullptr;
        return Py_BuildValue("Nd", payload, update_s);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_decode_viterbi_toggles(PyObject*, PyObject* args) {
    PyObject *capsule = nullptr, *syndrome_obj = nullptr, *phys_obj = nullptr, *guide_obj = nullptr;
    int k = 0;
    double delta = 0.0, alpha = 0.8;
    if (!PyArg_ParseTuple(args, "OOOOidd", &capsule, &syndrome_obj, &phys_obj, &guide_obj, &k, &delta, &alpha)) {
        return nullptr;
    }
    try {
        auto* handle = guided_from_capsule(capsule);
        DoubleSpanOwner phys_span, guide_span;
        phys_span.parse(phys_obj, "phys_probs");
        guide_span.parse(guide_obj, "guide_probs");
        auto syndrome = parse_syndrome_limbs(syndrome_obj, handle->model->n_limbs);

        ViterbiSupportResult vres;
        std::exception_ptr failure;
        {
            Py_BEGIN_ALLOW_THREADS
            try {
                std::lock_guard<std::mutex> lock(handle->mutex);
                auto& aux = get_or_init_aux(*handle);
                update_corr_dense(*handle, aux, phys_span.ptr, phys_span.size, guide_span.ptr, guide_span.size, 0.0, true);
                vres = decode_viterbi_support_native(
                    *handle->model, handle->guide_no_error_log_const, handle->guide_toggle_logodds,
                    syndrome, k, delta, alpha
                );
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);
        PyObject* cols_list = PyList_New(static_cast<Py_ssize_t>(vres.toggled_orig_cols.size()));
        if (!cols_list) return nullptr;
        for (std::size_t i = 0; i < vres.toggled_orig_cols.size(); ++i) {
            PyList_SET_ITEM(cols_list, static_cast<Py_ssize_t>(i), PyLong_FromLong(vres.toggled_orig_cols[i]));
        }
        return Py_BuildValue("OddN", vres.ok ? Py_True : Py_False, vres.best_logmass, vres.wall_s, cols_list);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_make_coupled_bp_engine(PyObject*, PyObject* args) {
    int m_A = 0, n_A = 0, m_B = 0, n_B = 0;
    PyObject *st_A = nullptr, *col_A = nullptr, *p_A = nullptr;
    PyObject *st_B = nullptr, *col_B = nullptr, *p_B = nullptr;
    PyObject *am_ac = nullptr, *am_bc = nullptr, *am_p = nullptr, *am_eb1 = nullptr, *am_eb0 = nullptr;
    PyObject *bm_bc = nullptr, *bm_ac = nullptr, *bm_p = nullptr, *bm_ea1 = nullptr, *bm_ea0 = nullptr;
    if (!PyArg_ParseTuple(
            args, "iiOOOiiOOOOOOOOOOOOO",
            &m_A, &n_A, &st_A, &col_A, &p_A,
            &m_B, &n_B, &st_B, &col_B, &p_B,
            &am_ac, &am_bc, &am_p, &am_eb1, &am_eb0,
            &bm_bc, &bm_ac, &bm_p, &bm_ea1, &bm_ea0)) {
        return nullptr;
    }
    try {
        auto eng = std::make_unique<CoupledEngine>();
        eng->m_A = m_A; eng->n_A = n_A;
        eng->m_B = m_B; eng->n_B = n_B;

        std::vector<int> v_st_A, v_col_A, v_st_B, v_col_B;
        parse_int32_vec(st_A, v_st_A, "starts_A");
        parse_int32_vec(col_A, v_col_A, "cols_A");
        parse_double_vec_any(p_A, eng->priors_A_base, "priors_A");
        parse_int32_vec(st_B, v_st_B, "starts_B");
        parse_int32_vec(col_B, v_col_B, "cols_B");
        parse_double_vec_any(p_B, eng->priors_B_base, "priors_B");

        eng->bp_A.init(m_A, n_A, v_st_A.data(), v_col_A.data(), eng->priors_A_base.data());
        eng->bp_B.init(m_B, n_B, v_st_B.data(), v_col_B.data(), eng->priors_B_base.data());

        for (int r = 0; r < m_A; ++r) {
            if (v_st_A[r] == v_st_A[r + 1]) eng->empty_target_rows.push_back(r);
        }
        eng->l_prior_A_base.resize(static_cast<std::size_t>(n_A));
        eng->l_prior_A_base_f32.resize(static_cast<std::size_t>(n_A));
        eng->base_no_c_A.resize(static_cast<std::size_t>(n_A));
        eng->base_tog_lo_A.resize(static_cast<std::size_t>(n_A));
        eng->base_ll_A_zero = 0.0;
        for (int j = 0; j < n_A; ++j) {
            const double p_raw = eng->priors_A_base[static_cast<std::size_t>(j)];
            const double p = std::min(1.0 - 1e-12, std::max(1e-12, p_raw));
            const double lp = std::log((1.0 - p) / p);
            if (lp <= 0.0) eng->a_base_all_positive = false;
            eng->l_prior_A_base[static_cast<std::size_t>(j)] = lp;
            eng->l_prior_A_base_f32[static_cast<std::size_t>(j)] = static_cast<float>(lp);
            const double nc = std::log1p(-p_raw);
            eng->base_no_c_A[static_cast<std::size_t>(j)] = nc;
            eng->base_tog_lo_A[static_cast<std::size_t>(j)] = std::log(p_raw) - nc;
            eng->base_ll_A_zero += nc;
        }

        eng->l_prior_B_base.resize(static_cast<std::size_t>(n_B));
        eng->l_prior_B_base_f32.resize(static_cast<std::size_t>(n_B));
        for (int j = 0; j < n_B; ++j) {
            const double p = std::min(1.0 - 1e-12, std::max(1e-12, eng->priors_B_base[static_cast<std::size_t>(j)]));
            const double lp = std::log((1.0 - p) / p);
            if (lp <= 0.0) eng->b_base_all_positive = false;
            eng->l_prior_B_base[static_cast<std::size_t>(j)] = lp;
            eng->l_prior_B_base_f32[static_cast<std::size_t>(j)] = static_cast<float>(lp);
        }

        std::vector<int> v_am_ac, v_am_bc, v_bm_bc, v_bm_ac;
        std::vector<double> v_am_p, v_am_eb1, v_am_eb0, v_bm_p, v_bm_ea1, v_bm_ea0;
        parse_int32_vec(am_ac, v_am_ac, "am_acol");
        parse_int32_vec(am_bc, v_am_bc, "am_bcol");
        parse_double_vec_any(am_p, v_am_p, "am_p");
        parse_double_vec_any(am_eb1, v_am_eb1, "am_p_eb1");
        parse_double_vec_any(am_eb0, v_am_eb0, "am_p_eb0");

        parse_int32_vec(bm_bc, v_bm_bc, "bm_bcol");
        parse_int32_vec(bm_ac, v_bm_ac, "bm_acol");
        parse_double_vec_any(bm_p, v_bm_p, "bm_p");
        parse_double_vec_any(bm_ea1, v_bm_ea1, "bm_p_ea1");
        parse_double_vec_any(bm_ea0, v_bm_ea0, "bm_p_ea0");

        eng->init_csr_maps(
            v_am_ac, v_am_bc, v_am_p, v_am_eb1, v_am_eb0,
            v_bm_bc, v_bm_ac, v_bm_p, v_bm_ea1, v_bm_ea0
        );

        eng->qa_scratch.assign(static_cast<std::size_t>(n_A), 0.0);
        eng->qb_scratch.assign(static_cast<std::size_t>(n_B), 0.0);
        eng->pb_scratch.resize(static_cast<std::size_t>(n_B));
        eng->pb_cond_scratch.resize(static_cast<std::size_t>(n_B));
        eng->pa_scratch.resize(static_cast<std::size_t>(n_A));
        eng->qa_guide_scratch.resize(static_cast<std::size_t>(n_A));
        eng->qa_guide_alt_scratch.resize(static_cast<std::size_t>(n_A));
        eng->qb_guide_scratch.resize(static_cast<std::size_t>(n_B));
        eng->qb_vit_scratch.resize(static_cast<std::size_t>(n_B));
        eng->pa_vit_scratch.resize(static_cast<std::size_t>(n_A));
        eng->vit_b_mark.assign(static_cast<std::size_t>(n_B), 0U);
        eng->l_chk_a_scratch.resize(static_cast<std::size_t>(n_A));
        eng->l_chk_b_scratch.resize(static_cast<std::size_t>(n_B));
        eng->no_c_scratch.resize(static_cast<std::size_t>(n_A));
        eng->tog_lo_scratch.resize(static_cast<std::size_t>(n_A));
        eng->g_no_c_scratch.resize(static_cast<std::size_t>(n_A));
        eng->g_tog_lo_scratch.resize(static_cast<std::size_t>(n_A));
        eng->g_no_c_alt_scratch.resize(static_cast<std::size_t>(n_A));
        eng->g_tog_lo_alt_scratch.resize(static_cast<std::size_t>(n_A));

        eng->pa_given_sb_zero.resize(static_cast<std::size_t>(n_A));
        eng->map_b_to_a_full(eng->qb_scratch.data(), eng->pa_given_sb_zero.data());
        eng->l_prior_A_sb_zero.resize(static_cast<std::size_t>(n_A));
        eng->l_prior_A_sb_zero_f32.resize(static_cast<std::size_t>(n_A));
        eng->no_c_sb_zero.resize(static_cast<std::size_t>(n_A));
        eng->tog_lo_sb_zero.resize(static_cast<std::size_t>(n_A));
        for (int j = 0; j < n_A; ++j) {
            const double p_sb0 = eng->pa_given_sb_zero[static_cast<std::size_t>(j)];
            const double p_clp = std::min(1.0 - 1e-12, std::max(1e-12, p_sb0));
            const double lp_sb0 = std::log((1.0 - p_clp) / p_clp);
            if (lp_sb0 <= 0.0) eng->a_helper_zero_all_positive = false;
            eng->l_prior_A_sb_zero[static_cast<std::size_t>(j)] = lp_sb0;
            eng->l_prior_A_sb_zero_f32[static_cast<std::size_t>(j)] = static_cast<float>(lp_sb0);
            const double nc = std::log1p(-p_sb0);
            eng->no_c_sb_zero[static_cast<std::size_t>(j)] = nc;
            eng->tog_lo_sb_zero[static_cast<std::size_t>(j)] = std::log(p_sb0) - nc;
        }

        eng->pb_given_sa_zero.resize(static_cast<std::size_t>(n_B));
        eng->map_a_to_b_full(eng->qa_scratch.data(), eng->pb_given_sa_zero.data());
        eng->l_prior_B_sa_zero.resize(static_cast<std::size_t>(n_B));
        eng->l_prior_B_sa_zero_f32.resize(static_cast<std::size_t>(n_B));
        for (int j = 0; j < n_B; ++j) {
            const double p_sa0 = eng->pb_given_sa_zero[static_cast<std::size_t>(j)];
            const double p_clp = std::min(1.0 - 1e-12, std::max(1e-12, p_sa0));
            const double lp_sa0 = std::log((1.0 - p_clp) / p_clp);
            eng->l_prior_B_sa_zero[static_cast<std::size_t>(j)] = lp_sa0;
            eng->l_prior_B_sa_zero_f32[static_cast<std::size_t>(j)] = static_cast<float>(lp_sa0);
        }

        return PyCapsule_New(eng.release(), "corr_coupled_bp_engine", coupled_destructor);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_coupled_infer_pa(PyObject*, PyObject* args) {
    // coupled_infer_pa(cap, sa_u8, sb_u8, two_way, iters_a, iters_b, sum_prod_b, l_ext_clip, out_pa, out_qb, out_pb[, stall_b])
    PyObject *cap = nullptr, *sa_obj = nullptr, *sb_obj = nullptr;
    PyObject *out_pa_obj = nullptr, *out_qb_obj = nullptr, *out_pb_obj = nullptr;
    int two_way = 1, iters_a = 10, iters_b = 40, sum_prod_b = 1, stall_b = 0;
    double l_ext_clip = 11.512925464970229;
    if (!PyArg_ParseTuple(
            args, "OOOiiiidOOO|i",
            &cap, &sa_obj, &sb_obj, &two_way, &iters_a, &iters_b, &sum_prod_b, &l_ext_clip,
            &out_pa_obj, &out_qb_obj, &out_pb_obj, &stall_b)) {
        return nullptr;
    }
    try {
        auto* eng = coupled_from_capsule(cap);
        ByteSpanOwner sa_span, sb_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");

        Py_buffer pa_buf{}, qb_buf{}, pb_buf{};
        if (PyObject_GetBuffer(out_pa_obj, &pa_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0)
            throw std::runtime_error("out_pa must be writable C-contiguous float64 array");
        if (PyObject_GetBuffer(out_qb_obj, &qb_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            PyBuffer_Release(&pa_buf);
            throw std::runtime_error("out_qb must be writable C-contiguous float64 array");
        }
        if (PyObject_GetBuffer(out_pb_obj, &pb_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
            PyBuffer_Release(&pa_buf); PyBuffer_Release(&qb_buf);
            throw std::runtime_error("out_pb must be writable C-contiguous float64 array");
        }

        double* out_pa = static_cast<double*>(pa_buf.buf);
        double* out_qb = static_cast<double*>(qb_buf.buf);
        double* out_pb = static_cast<double*>(pb_buf.buf);

        int b_rw = 0, b_iters = 0, a0_rw = 0, a0_iters = 0;
        bool sb_zero = false;
        double wall_s = 0.0;
        {
            Py_BEGIN_ALLOW_THREADS
            std::lock_guard<std::mutex> lock(eng->mutex);
            const double t0 = now_seconds();
            b_rw = eng->infer_pa_internal(
                sa_span.ptr, sb_span.ptr, two_way, iters_a, iters_b, sum_prod_b,
                l_ext_clip, stall_b, out_pa, out_qb, out_pb,
                b_iters, a0_rw, a0_iters, sb_zero
            );
            wall_s = now_seconds() - t0;
            Py_END_ALLOW_THREADS
        }

        PyBuffer_Release(&pa_buf);
        PyBuffer_Release(&qb_buf);
        PyBuffer_Release(&pb_buf);
        return Py_BuildValue("iiiid", b_rw, b_iters, a0_rw, a0_iters, wall_s);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_coupled_map_b_to_a(PyObject*, PyObject* args) {
    PyObject *cap = nullptr, *qb_obj = nullptr, *out_pa_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &cap, &qb_obj, &out_pa_obj)) return nullptr;
    try {
        auto* eng = coupled_from_capsule(cap);
        std::vector<double> qb_vec;
        parse_double_vec_any(qb_obj, qb_vec, "qb");
        if (static_cast<int>(qb_vec.size()) != eng->n_B) throw std::runtime_error("qb length mismatch");
        std::lock_guard<std::mutex> lock(eng->mutex);
        std::vector<double> tmp_pa(static_cast<std::size_t>(eng->n_A));
        eng->map_b_to_a(qb_vec.data(), tmp_pa.data());
        return make_float64_bytes_or_write_buf(out_pa_obj, tmp_pa.data(), static_cast<std::size_t>(eng->n_A));
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_coupled_guide_a(PyObject*, PyObject* args) {
    // coupled_guide_a(cap, sa_u8, pa_obj, sum_product, schedule, max_iters, scale, mode, beta, eps0, clip_hi, out_qa_obj)
    PyObject *cap = nullptr, *sa_obj = nullptr, *pa_obj = nullptr, *out_qa_obj = nullptr;
    int sum_prod = 0, sched = 0, max_iters = 20, mode = 0;
    double scale = 0.625, beta = 0.5, eps0 = 0.25, clip_hi = 1.0 - 1e-6;
    if (!PyArg_ParseTuple(
            args, "OOOiiididddO",
            &cap, &sa_obj, &pa_obj, &sum_prod, &sched, &max_iters, &scale,
            &mode, &beta, &eps0, &clip_hi, &out_qa_obj)) {
        return nullptr;
    }
    try {
        auto* eng = coupled_from_capsule(cap);
        ByteSpanOwner sa_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        DoubleSpanOwner pa_span;
        pa_span.parse(pa_obj, "pa");
        if (static_cast<int>(pa_span.size) != eng->n_A) throw std::runtime_error("pa length mismatch");

        Py_buffer qa_buf{};
        if (PyObject_GetBuffer(out_qa_obj, &qa_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0)
            throw std::runtime_error("out_qa must be writable C-contiguous float64 array");
        double* out_qa = static_cast<double*>(qa_buf.buf);

        int rw = 0, iters = 0;
        double wall_s = 0.0;
        {
            Py_BEGIN_ALLOW_THREADS
            std::lock_guard<std::mutex> lock(eng->mutex);
            const double t0 = now_seconds();
            eng->bp_A.set_priors(pa_span.ptr);
            rw = eng->bp_A.run(sa_span.ptr, sum_prod, sched, max_iters, scale, true, iters);
            eng->bp_A.build_guide(mode, beta, eps0, clip_hi, out_qa);
            wall_s = now_seconds() - t0;
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&qa_buf);
        return Py_BuildValue("iid", rw, iters, wall_s);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_coupled_guide_b(PyObject*, PyObject* args) {
    // coupled_guide_b(cap, sb_u8, pb_obj, sum_product, schedule, max_iters, scale, mode, beta, eps0, clip_hi, out_qb_obj)
    PyObject *cap = nullptr, *sb_obj = nullptr, *pb_obj = nullptr, *out_qb_obj = nullptr;
    int sum_prod = 1, sched = 1, max_iters = 10, mode = 3;
    double scale = 0.625, beta = 0.5, eps0 = 0.25, clip_hi = 1.0 - 1e-6;
    if (!PyArg_ParseTuple(
            args, "OOOiiididddO",
            &cap, &sb_obj, &pb_obj, &sum_prod, &sched, &max_iters, &scale,
            &mode, &beta, &eps0, &clip_hi, &out_qb_obj)) {
        return nullptr;
    }
    try {
        auto* eng = coupled_from_capsule(cap);
        ByteSpanOwner sb_span;
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");
        DoubleSpanOwner pb_span;
        pb_span.parse(pb_obj, "pb");
        if (static_cast<int>(pb_span.size) != eng->n_B) throw std::runtime_error("pb length mismatch");

        Py_buffer qb_buf{};
        if (PyObject_GetBuffer(out_qb_obj, &qb_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0)
            throw std::runtime_error("out_qb must be writable C-contiguous float64 array");
        double* out_qb = static_cast<double*>(qb_buf.buf);

        int rw = 0, iters = 0;
        double wall_s = 0.0;
        {
            Py_BEGIN_ALLOW_THREADS
            std::lock_guard<std::mutex> lock(eng->mutex);
            const double t0 = now_seconds();
            eng->bp_B.set_priors(pb_span.ptr);
            rw = eng->bp_B.run(sb_span.ptr, sum_prod, sched, max_iters, scale, true, iters);
            eng->bp_B.build_guide(mode, beta, eps0, clip_hi, out_qb);
            wall_s = now_seconds() - t0;
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&qb_buf);
        return Py_BuildValue("iid", rw, iters, wall_s);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyObject* py_coupled_bp_solve_a(PyObject*, PyObject* args) {
    // coupled_bp_solve_a(cap, sa_u8, pa_obj, sum_product, schedule, max_iters, scale, mode, beta, eps0, clip_hi, out_qa_obj)
    PyObject *cap = nullptr, *sa_obj = nullptr, *pa_obj = nullptr, *out_qa_obj = nullptr;
    int sum_prod = 1, sched = 1, max_iters = 15, mode = 0;
    double scale = 0.625, beta = 0.5, eps0 = 0.25, clip_hi = 1.0 - 1e-6;
    if (!PyArg_ParseTuple(
            args, "OOOiiididddO",
            &cap, &sa_obj, &pa_obj, &sum_prod, &sched, &max_iters, &scale,
            &mode, &beta, &eps0, &clip_hi, &out_qa_obj)) {
        return nullptr;
    }
    try {
        auto* eng = coupled_from_capsule(cap);
        ByteSpanOwner sa_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        DoubleSpanOwner pa_span;
        pa_span.parse(pa_obj, "pa");
        if (static_cast<int>(pa_span.size) != eng->n_A) throw std::runtime_error("pa length mismatch");

        Py_buffer qa_buf{};
        if (PyObject_GetBuffer(out_qa_obj, &qa_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0)
            throw std::runtime_error("out_qa must be writable C-contiguous float64 array");
        double* out_qa = static_cast<double*>(qa_buf.buf);

        int rw = 0, iters = 0;
        double wall_s = 0.0;
        double min_abs_post = std::numeric_limits<double>::infinity();
        std::vector<int> toggled;
        {
            Py_BEGIN_ALLOW_THREADS
            std::lock_guard<std::mutex> lock(eng->mutex);
            const double t0 = now_seconds();
            eng->bp_A.set_priors(pa_span.ptr);
            rw = eng->bp_A.run(sa_span.ptr, sum_prod, sched, max_iters, scale, true, iters);
            eng->bp_A.build_guide(mode, beta, eps0, clip_hi, out_qa);
            if (rw == 0) {
                for (int j = 0; j < eng->n_A; ++j) {
                    const double ap = std::abs(eng->bp_A.post[j]);
                    if (ap < min_abs_post) min_abs_post = ap;
                    if (eng->bp_A.post[j] <= 0.0) toggled.push_back(j);
                }
            }
            wall_s = now_seconds() - t0;
            Py_END_ALLOW_THREADS
        }
        PyBuffer_Release(&qa_buf);
        PyObject* cols_list = PyList_New(static_cast<Py_ssize_t>(toggled.size()));
        if (!cols_list) return nullptr;
        for (std::size_t i = 0; i < toggled.size(); ++i) {
            PyList_SET_ITEM(cols_list, static_cast<Py_ssize_t>(i), PyLong_FromLong(toggled[i]));
        }
        return Py_BuildValue("iiddN", rw, iters, wall_s, min_abs_post, cols_list);
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

bool unique_terminal_consensus_native(const DecodeResult& r0, const DecodeResult& r1, int n_logical_limbs) noexcept {
    if (!r0.ok || !r1.ok) return false;
    if (r0.terminal_log_masses.size() != 1 || r1.terminal_log_masses.size() != 1) return false;
    const LogicalMask& l0 = r0.terminal_log_masses.begin()->first;
    const LogicalMask& l1 = r1.terminal_log_masses.begin()->first;
    for (int i = 0; i < n_logical_limbs; ++i) {
        if (l0[static_cast<std::size_t>(i)] != l1[static_cast<std::size_t>(i)]) return false;
    }
    return true;
}

bool select_lane_second_wins(const DecodeResult& r0, const DecodeResult& r1) noexcept {
    auto metrics = [](const DecodeResult& r, int& ok, double& ev, double& gap, double& post) noexcept {
        ok = r.ok ? 1 : 0;
        const double neg_inf = -std::numeric_limits<double>::infinity();
        ev = (r.ok && std::isfinite(r.log_evidence)) ? r.log_evidence : neg_inf;
        gap = std::isnan(r.terminal_top_log_mass_gap) ? neg_inf : r.terminal_top_log_mass_gap;
        if (!r.terminal_log_masses.empty() && std::isfinite(ev)) {
            double mx = neg_inf;
            for (const auto& kv : r.terminal_log_masses) {
                if (kv.second > mx) mx = kv.second;
            }
            post = std::exp(mx - ev);
        } else {
            post = neg_inf;
        }
    };
    int ok0 = 0, ok1 = 0;
    double ev0 = 0.0, gap0 = 0.0, post0 = 0.0;
    double ev1 = 0.0, gap1 = 0.0, post1 = 0.0;
    metrics(r0, ok0, ev0, gap0, post0);
    metrics(r1, ok1, ev1, gap1, post1);
    if (ok1 != ok0) return ok1 > ok0;
    if (ev1 != ev0) return ev1 > ev0;
    if (gap1 != gap0) return gap1 > gap0;
    if (post1 != post0) return post1 > post0;
    return false;  // Tie breaks in favor of index 0 (forward)
}

PyObject* py_decode_coupled_shot_fast(PyObject*, PyObject* args) {
    // decode_coupled_shot_fast(
    //   eng_cap, h0_cap, h1_cap_or_none, sa_obj, sb_obj,
    //   mode_int, iters_a_pre, iters_b_sp, l_ext_clip, stall_b,
    //   use_s0, s0_margin, s0_max_weight, s0_max_iters, s0_stall,
    //   stage1_k, stage1_delta, stage2_k, stage2_delta,
    //   alpha, gamma, score_mode, stage2_sp_guide
    // ) -> (ok_int, logical_hat_pylong_or_none, stage_int, b_conv_int, transitions_u64, wall_s)
    PyObject *eng_cap = nullptr, *h0_cap = nullptr, *h1_cap = nullptr;
    PyObject *sa_obj = nullptr, *sb_obj = nullptr;
    int mode_int = 2, iters_a_pre = 8, iters_b_sp = 25, stall_b = 0;
    double l_ext_clip = 11.512925464970229;
    int use_s0 = 0, s0_max_weight = 100000, s0_max_iters = 15, s0_stall = 0;
    double s0_margin = 0.25;
    int stage1_k = 512, stage2_k = 8192, score_mode = 0, stage2_sp_guide = 0;
    double stage1_delta = 16.0, stage2_delta = 16.0, alpha = 0.8, gamma = 0.0;
    double pre_s0_margin = -1.0;
    int stage1_fast_k = 0;
    double stage1_fast_delta = 16.0;
    int fast_f32_flags = 0;
    int rescue_flags = 0;
    int relay_legs = 6;
    int pre_max_weight = -1;

    PyObject *hb0_cap = Py_None, *hb1_cap = Py_None;
    int viterbi_b_k = 1024;
    double viterbi_b_delta = 16.0;
    int abort_s2_b_unconv = 0;

    if (!PyArg_ParseTuple(
            args, "OOOOOiiidiidiiiididddii|didiiiiOOidi",
            &eng_cap, &h0_cap, &h1_cap, &sa_obj, &sb_obj,
            &mode_int, &iters_a_pre, &iters_b_sp, &l_ext_clip, &stall_b,
            &use_s0, &s0_margin, &s0_max_weight, &s0_max_iters, &s0_stall,
            &stage1_k, &stage1_delta, &stage2_k, &stage2_delta,
            &alpha, &gamma, &score_mode, &stage2_sp_guide,
            &pre_s0_margin, &stage1_fast_k, &stage1_fast_delta,
            &fast_f32_flags, &rescue_flags, &relay_legs, &pre_max_weight,
            &hb0_cap, &hb1_cap, &viterbi_b_k, &viterbi_b_delta, &abort_s2_b_unconv)) {
        return nullptr;
    }

    try {
        auto* eng = coupled_from_capsule(eng_cap);
        DualGuidedModel* h0 = (h0_cap != Py_None) ? guided_from_capsule(h0_cap) : nullptr;
        DualGuidedModel* h1 = (h1_cap != Py_None) ? guided_from_capsule(h1_cap) : nullptr;
        DualGuidedModel* hb0 = (hb0_cap != Py_None) ? guided_from_capsule(hb0_cap) : nullptr;
        DualGuidedModel* hb1 = (hb1_cap != Py_None) ? guided_from_capsule(hb1_cap) : nullptr;
        if (stage1_k > 0 && h0 == nullptr) {
            throw std::runtime_error("h0_cap is required when stage1_k > 0");
        }
        ByteSpanOwner sa_span, sb_span;
        sa_span.parse(sa_obj, static_cast<std::size_t>(eng->m_A), "sa");
        sb_span.parse(sb_obj, static_cast<std::size_t>(eng->m_B), "sb");

        const bool use_f32 = (fast_f32_flags & 1) != 0;
        const bool use_fast_upd = (fast_f32_flags & 2) != 0;
        const bool use_nms_pre = (fast_f32_flags & 4) != 0;
        const bool reuse_nms_a0 = (fast_f32_flags & 8) != 0;
        const int eff_pre_max_w = (pre_max_weight >= 0) ? pre_max_weight : s0_max_weight;

        auto update_lane = [&](
            DualGuidedModel& h, FastHandleAux& aux,
            const double* nc, const double* tl,
            const double* gnc, const double* gtl,
            const double* gq
        ) {
            if (use_fast_upd) {
                update_corr_fast_precomputed(h, aux, nc, tl, gnc, gtl, gq);
            } else {
                update_corr_precomputed(h, aux, nc, tl, gnc, gtl, gq);
            }
        };

        bool out_ok = false;
        LogicalMask out_logical{};
        int n_logical_limbs = (h0 != nullptr) ? h0->model->n_logical_limbs : 1;
        int out_stage = 0;
        int out_b_conv = 1;
        int out_vit_b_used = 0;
        std::uint64_t out_transitions = 0;
        double wall_s = 0.0;
        std::exception_ptr failure;

        {
            Py_BEGIN_ALLOW_THREADS
            try {
                const double t0 = now_seconds();
                bool sa_zero = true;
                for (int r = 0; r < eng->m_A; ++r) {
                    if (sa_span.ptr[r]) { sa_zero = false; break; }
                }
                if (sa_zero) {
                    out_ok = true;
                    out_stage = 0;
                    out_b_conv = 1;
                    out_transitions = 0;
                } else {
                    std::lock_guard<std::mutex> lock_eng(eng->mutex);
                    if (h0 != nullptr) eng->ensure_orig_logical(*h0->model);

                    const double* pa_use = nullptr;
                    bool is_base_pa = false;
                    bool is_sb_zero = false;
                    int b_rw = 0, b_iters = 0, a0_rw = 0, a0_iters = 0;
                    int orig_a0_rw = 0, orig_b_rw = 0;
                    const bool eager_rescue = ((rescue_flags & 64) != 0) || (stage1_k <= 0);
                    const int r1_rescue = eager_rescue ? rescue_flags : 0;
                    bool done = false;

                    if (mode_int == 0) {
                        pa_use = eng->priors_A_base.data();
                        is_base_pa = true;
                    } else if (pre_s0_margin >= 0.0) {
                        // Fused Pre-Gate + A->B Pre-Pass: solve s_A on base priors first;
                        // if s_A converges inside the unique ball with high LLR margin, skip s_B completely!
                        // On compact spacetime blocks (m_A <= 320, e.g. d <= 6), cap uncorrelated multi-fault
                        // bypass to weight <= 2 whenever s_B != 0 so cross-sector Y faults are never missed.
                        int dyn_pre_max_w = eff_pre_max_w;
                        if (pre_max_weight < 0 && eng->m_A <= 320) {
                            bool sb_z = true;
                            for (int r = 0; r < eng->m_B; ++r) {
                                if (sb_span.ptr[r]) { sb_z = false; break; }
                            }
                            if (!sb_z) dyn_pre_max_w = 2;
                        }
                        const int pre_iters = use_nms_pre ? std::max(8, iters_a_pre) : ((iters_a_pre > 0) ? iters_a_pre : s0_max_iters);
                        const int pre_sp = use_nms_pre ? 0 : 1;
                        const float pre_scale = use_nms_pre ? 0.75f : 0.625f;
                        bool a0_f32_on_base = false;
                        if (use_f32 || use_nms_pre) {
                            a0_rw = eng->bp_A.run_f32(
                                sa_span.ptr, pre_sp, 1, pre_iters, pre_scale, true, a0_iters, true, stall_b,
                                eng->l_prior_A_base_f32.data(), false, true, static_cast<float>(pre_s0_margin)
                            );
                            a0_f32_on_base = true;
                            if (a0_rw == 0) {
                                float min_abs_pf = std::numeric_limits<float>::infinity();
                                int w_a0 = 0;
                                LogicalMask hat_bp{};
                                for (int j = 0; j < eng->n_A; ++j) {
                                    const float pv = eng->bp_A.post_f32[j];
                                    const float ap = std::abs(pv);
                                    if (ap < min_abs_pf) min_abs_pf = ap;
                                    if (pv <= 0.0f) {
                                        ++w_a0;
                                        const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                        for (int l = 0; l < n_logical_limbs; ++l) {
                                            hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                        }
                                    }
                                }
                                if (w_a0 <= dyn_pre_max_w && static_cast<double>(min_abs_pf) >= pre_s0_margin) {
                                    out_ok = true;
                                    out_logical = hat_bp;
                                    out_stage = 0;
                                    out_b_conv = 1;
                                    done = true;
                                }
                            }
                        } else {
                            eng->bp_A.set_priors_precomputed(eng->priors_A_base.data(), eng->l_prior_A_base.data(), 1);
                            a0_rw = eng->bp_A.run(sa_span.ptr, pre_sp, 1, pre_iters, static_cast<double>(pre_scale), true, a0_iters, true, stall_b);
                            if (a0_rw == 0) {
                                double min_abs_p = std::numeric_limits<double>::infinity();
                                int w_a0 = 0;
                                LogicalMask hat_bp{};
                                for (int j = 0; j < eng->n_A; ++j) {
                                    const double pv = eng->bp_A.post[j];
                                    const double ap = std::abs(pv);
                                    if (ap < min_abs_p) min_abs_p = ap;
                                    if (pv <= 0.0) {
                                        ++w_a0;
                                        const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                        for (int l = 0; l < n_logical_limbs; ++l) {
                                            hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                        }
                                    }
                                }
                                if (w_a0 <= dyn_pre_max_w && min_abs_p >= pre_s0_margin) {
                                    out_ok = true;
                                    out_logical = hat_bp;
                                    out_stage = 0;
                                    out_b_conv = 1;
                                    done = true;
                                }
                            }
                        }
                        if (!done) {
                            if (rescue_flags == 0 && !use_f32 && !use_nms_pre) {
                                if (mode_int == 1 || iters_a_pre <= 0) {
                                    b_rw = eng->infer_pa_internal(
                                        sa_span.ptr, sb_span.ptr, 0, 0, iters_b_sp, 1,
                                        l_ext_clip, stall_b, eng->pa_scratch.data(), nullptr, nullptr,
                                        b_iters, a0_rw, a0_iters, is_sb_zero
                                    );
                                } else {
                                    b_rw = eng->infer_pa_after_a0(
                                        sb_span.ptr, a0_rw, iters_b_sp, l_ext_clip, stall_b,
                                        eng->pa_scratch.data(), is_sb_zero
                                    );
                                }
                                orig_a0_rw = a0_rw;
                                orig_b_rw = b_rw;
                            } else {
                                const int two_way = (mode_int == 1) ? 0 : 1;
                                const bool reuse_a0 = ((!use_nms_pre) || reuse_nms_a0) && (two_way != 0) && (iters_a_pre > 0);
                                b_rw = eng->infer_pa_with_rescue(
                                    sa_span.ptr, sb_span.ptr, two_way, iters_a_pre, iters_b_sp, 1,
                                    l_ext_clip, stall_b, use_f32, r1_rescue, relay_legs,
                                    reuse_a0, a0_f32_on_base && reuse_a0, a0_rw, eng->pa_scratch.data(),
                                    is_sb_zero, orig_a0_rw, orig_b_rw
                                );
                            }
                            pa_use = eng->pa_scratch.data();
                        }
                    } else {
                        const int two_way = (mode_int == 1) ? 0 : 1;
                        if (rescue_flags == 0 && !use_f32) {
                            b_rw = eng->infer_pa_internal(
                                sa_span.ptr, sb_span.ptr, two_way, iters_a_pre, iters_b_sp, 1,
                                l_ext_clip, stall_b, eng->pa_scratch.data(), nullptr, nullptr,
                                b_iters, a0_rw, a0_iters, is_sb_zero
                            );
                            orig_a0_rw = a0_rw;
                            orig_b_rw = b_rw;
                        } else {
                            b_rw = eng->infer_pa_with_rescue(
                                sa_span.ptr, sb_span.ptr, two_way, iters_a_pre, iters_b_sp, 1,
                                l_ext_clip, stall_b, use_f32, r1_rescue, relay_legs,
                                false, false, 0, eng->pa_scratch.data(),
                                is_sb_zero, orig_a0_rw, orig_b_rw
                            );
                        }
                        pa_use = eng->pa_scratch.data();
                    }
                    if (!done) out_b_conv = (b_rw == 0) ? 1 : 0;

                    bool bp_a_priors_set = false;
                    const float* lf_a_base = use_f32 ? eng->l_prior_A_base_f32.data() : nullptr;
                    const float* lf_a_sb0 = use_f32 ? eng->l_prior_A_sb_zero_f32.data() : nullptr;
                    auto set_bp_a_priors = [&]() noexcept {
                        if (bp_a_priors_set) return;
                        if (is_base_pa) {
                            eng->bp_A.set_priors_precomputed(eng->priors_A_base.data(), eng->l_prior_A_base.data(), 1, true, lf_a_base);
                        } else if (is_sb_zero) {
                            eng->bp_A.set_priors_precomputed(eng->pa_given_sb_zero.data(), eng->l_prior_A_sb_zero.data(), 2, true, lf_a_sb0);
                        } else {
                            eng->bp_A.set_priors_subset(
                                eng->pa_given_sb_zero.data(), eng->l_prior_A_sb_zero.data(),
                                pa_use, eng->coupled_cols_A, 2, lf_a_sb0
                            );
                        }
                        bp_a_priors_set = true;
                    };

                    // Pure BP-only mode (stage1_k <= 0) or Stage-0 unique-ball fast-accept gate
                    int rw_s0_saved = -1;
                    if (!done && (stage1_k <= 0 || use_s0 != 0)) {
                        set_bp_a_priors();
                        int s0_iters = 0;
                        int rw_s0 = eng->bp_A.run_auto(
                            use_f32, sa_span.ptr, 1, 1, s0_max_iters, 0.625, true, s0_iters,
                            (stage1_k <= 0), s0_stall, (stage1_k > 0) ? static_cast<float>(s0_margin) : 0.0f
                        );
                        rw_s0_saved = rw_s0;
                        if (stage1_k <= 0) {
                            out_stage = 0;
                            if (rw_s0 > 0 && (rescue_flags & 4)) {
                                const int rw_ra0 = eng->bp_A.run_relay_rescue_f32(sa_span.ptr, rw_s0, relay_legs, 24, 1, 0x5050ULL);
                                if (rw_ra0 == 0 && eng->bp_A.relay_n_conv > 0) {
                                    out_ok = true;
                                    LogicalMask hat_bp{};
                                    for (int j : eng->bp_A.relay_sol_toggles[0]) {
                                        const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                        for (int l = 0; l < n_logical_limbs; ++l) {
                                            hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                        }
                                    }
                                    out_logical = hat_bp;
                                    done = true;
                                }
                            }
                            if (!done) {
                                if (rw_s0 == 0) {
                                    out_ok = true;
                                    LogicalMask hat_bp{};
                                    for (int j = 0; j < eng->n_A; ++j) {
                                        if (eng->bp_A.post[j] <= 0.0) {
                                            const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                            for (int l = 0; l < n_logical_limbs; ++l) {
                                                hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                            }
                                        }
                                    }
                                    out_logical = hat_bp;
                                } else {
                                    out_ok = false;
                                }
                                done = true;
                            }
                        } else if (rw_s0 == 0) {
                            double min_abs_p = std::numeric_limits<double>::infinity();
                            int w_s0 = 0;
                            LogicalMask hat_bp{};
                            for (int j = 0; j < eng->n_A; ++j) {
                                const double pv = eng->bp_A.post[j];
                                const double ap = std::abs(pv);
                                if (ap < min_abs_p) min_abs_p = ap;
                                if (pv <= 0.0) {
                                    ++w_s0;
                                    const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                    for (int l = 0; l < n_logical_limbs; ++l) {
                                        hat_bp[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                    }
                                }
                            }
                            if (w_s0 <= s0_max_weight && min_abs_p >= s0_margin) {
                                out_ok = true;
                                out_logical = hat_bp;
                                out_stage = 0;
                                done = true;
                            }
                        }
                    }

                    if (!done) {
                        std::array<std::uint64_t, kMaxLimbs> syndrome{};
                        for (int r = 0; r < eng->m_A; ++r) {
                            if (sa_span.ptr[r]) {
                                syndrome[static_cast<std::size_t>(r >> 6)] |= (std::uint64_t{1} << (r & 63));
                            }
                        }

                        // Stage 1: Flood NMS-20 B0 guide (with optional gentle floor when both SP & NMS fail to converge)
                        set_bp_a_priors();
                        int s1_iters = 0;
                        int rw_s1 = 0;
                        bool s1_use_b0 = true;
                        if (rw_s0_saved > 0 && (fast_f32_flags & 16)) {
                            rw_s1 = eng->bp_A.run_auto(use_f32, sa_span.ptr, 0, 1, 8, 0.625, true, s1_iters, false, 0);
                            s1_use_b0 = false;
                        } else {
                            rw_s1 = eng->bp_A.run_auto(use_f32, sa_span.ptr, 0, 0, 20, 0.625, true, s1_iters, false, 0);
                            s1_use_b0 = true;
                        }
                        if (!s1_use_b0) {
                            eng->bp_A.build_guide(3, 0.5, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                        } else if ((fast_f32_flags & 32) && b_rw > 0 && rw_s0_saved > 0) {
                            eng->bp_A.build_guide(0, 0.35, 0.25, 1.0 - 3e-4, eng->qa_guide_scratch.data());
                        } else {
                            eng->bp_A.build_guide(0, 0.5, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                        }
                        eng->prepare_column_log_weights(pa_use, is_base_pa, is_sb_zero, eng->qa_guide_scratch.data(), 0.0);

                        bool h0_s1_updated = false;
                        bool h1_s1_updated = false;

                        FastHandleAux* aux0 = (h0 != nullptr) ? &get_or_init_aux(*h0) : nullptr;
                        FastHandleAux* aux1 = (h1 != nullptr) ? &get_or_init_aux(*h1) : nullptr;

                        if (stage1_fast_k > 0 && stage1_fast_k < stage1_k && (mode_int == 0 || out_b_conv != 0) && s1_use_b0) {
                            DecodeResult rf_0, rf_1;
                            {
                                std::lock_guard<std::mutex> lock0(h0->mutex);
                                update_lane(
                                    *h0, *aux0, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                    eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                    eng->qa_guide_scratch.data()
                                );
                                h0_s1_updated = true;
                                rf_0 = decode_corr_dual_lazy(*h0, *aux0, syndrome, stage1_fast_k, stage1_fast_delta, alpha, 0, 0);
                            }
                            out_transitions += rf_0.stats.transition_evals;
                            if (h1 == nullptr) {
                                if (rf_0.ok && rf_0.terminal_log_masses.size() == 1) {
                                    out_ok = true;
                                    out_logical = rf_0.logical_hat;
                                    out_stage = 1;
                                    done = true;
                                }
                            } else if (rf_0.ok && rf_0.terminal_log_masses.size() == 1) {
                                {
                                    std::lock_guard<std::mutex> lock1(h1->mutex);
                                    update_lane(
                                        *h1, *aux1, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                        eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                        eng->qa_guide_scratch.data()
                                    );
                                    h1_s1_updated = true;
                                    rf_1 = decode_corr_dual_lazy(*h1, *aux1, syndrome, stage1_fast_k, stage1_fast_delta, alpha, 0, 0);
                                }
                                out_transitions += rf_1.stats.transition_evals;
                                if (unique_terminal_consensus_native(rf_0, rf_1, n_logical_limbs)) {
                                    out_ok = true;
                                    out_logical = rf_0.logical_hat;
                                    out_stage = 1;
                                    done = true;
                                }
                            }
                        }

                        bool r1_any_ok = false;
                        LogicalMask r1_fallback_logical{};
                        const bool severely_trapped_ab = (
                            mode_int == 3 && stage2_k > 0 && b_rw > 0 && !is_sb_zero
                            && rw_s0_saved > 0 && (rw_s1 * 24 >= eng->m_A)
                        );
                        if (!done && !severely_trapped_ab) {
                            DecodeResult r1_0, r1_1;
                            {
                                std::lock_guard<std::mutex> lock0(h0->mutex);
                                if (!h0_s1_updated) {
                                    update_lane(
                                        *h0, *aux0, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                        eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                        eng->qa_guide_scratch.data()
                                    );
                                }
                                r1_0 = decode_corr_dual_lazy(*h0, *aux0, syndrome, stage1_k, stage1_delta, alpha, 0, 0);
                            }
                            out_transitions += r1_0.stats.transition_evals;
                            if (r1_0.ok) {
                                r1_any_ok = true;
                                r1_fallback_logical = r1_0.logical_hat;
                            }

                            if (h1 == nullptr) {
                                if (stage2_k <= 0 || (r1_0.ok && r1_0.terminal_log_masses.size() == 1)) {
                                    out_ok = r1_0.ok;
                                    out_logical = r1_0.logical_hat;
                                    out_stage = 1;
                                    done = true;
                                }
                            } else if (stage2_k <= 0 || (r1_0.ok && r1_0.terminal_log_masses.size() == 1)) {
                                {
                                    std::lock_guard<std::mutex> lock1(h1->mutex);
                                    if (!h1_s1_updated) {
                                        update_lane(
                                            *h1, *aux1, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                            eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                            eng->qa_guide_scratch.data()
                                        );
                                    }
                                    r1_1 = decode_corr_dual_lazy(*h1, *aux1, syndrome, stage1_k, stage1_delta, alpha, 0, 0);
                                }
                                out_transitions += r1_1.stats.transition_evals;
                                const DecodeResult& sel1 = select_lane_second_wins(r1_0, r1_1) ? r1_1 : r1_0;
                                if (sel1.ok) {
                                    r1_any_ok = true;
                                    r1_fallback_logical = sel1.logical_hat;
                                }
                                if (stage2_k <= 0 || (sel1.ok && unique_terminal_consensus_native(r1_0, r1_1, n_logical_limbs))) {
                                    out_ok = sel1.ok;
                                    out_logical = sel1.logical_hat;
                                    out_stage = 1;
                                    done = true;
                                }
                            }
                        }

                        // Stage 2: Escalation (K <= stage2_k)
                        if (!done && stage2_k > 0 && mode_int == 3 && b_rw > 0 && !is_sb_zero) {
                            if (hb0 == nullptr && abort_s2_b_unconv != 0) {
                                out_stage = -2;
                                done = true;
                            } else if (hb0 != nullptr) {
                                std::array<std::uint64_t, kMaxLimbs> syndrome_b{};
                                for (int r = 0; r < eng->m_B; ++r) {
                                    if (sb_span.ptr[r]) {
                                        syndrome_b[static_cast<std::size_t>(r >> 6)] |= (std::uint64_t{1} << (r & 63));
                                    }
                                }
                                const float* lf_b_use = use_f32
                                    ? (eng->b_used_base ? eng->l_prior_B_base_f32.data() : eng->l_prior_B_sa_zero_f32.data())
                                    : nullptr;
                                if (eng->b_used_base) {
                                    eng->bp_B.set_priors_precomputed(eng->priors_B_base.data(), eng->l_prior_B_base.data(), 1, true, lf_b_use);
                                } else {
                                    eng->bp_B.set_priors_subset(
                                        eng->pb_given_sa_zero.data(), eng->l_prior_B_sa_zero.data(),
                                        eng->pb_scratch.data(), eng->coupled_cols_B, 2, lf_b_use
                                    );
                                }
                                int bg_iters = 0;
                                eng->bp_B.run_auto(use_f32, sb_span.ptr, 1, 1, 8, 0.625, true, bg_iters, false, 0);
                                eng->bp_B.build_guide(3, 0.5, 0.25, 1.0 - 1e-6, eng->qb_guide_scratch.data());

                                ViterbiSupportResult vf, vb;
                                {
                                    std::lock_guard<std::mutex> lock_b0(hb0->mutex);
                                    auto& aux_b0 = get_or_init_aux(*hb0);
                                    update_corr_dense(
                                        *hb0, aux_b0, eng->pb_scratch.data(), static_cast<std::size_t>(eng->n_B),
                                        eng->qb_guide_scratch.data(), static_cast<std::size_t>(eng->n_B), 0.0, true
                                    );
                                    vf = decode_viterbi_support_native(
                                        *hb0->model, hb0->guide_no_error_log_const, hb0->guide_toggle_logodds,
                                        syndrome_b, viterbi_b_k, viterbi_b_delta, alpha
                                    );
                                }
                                if (hb1 != nullptr) {
                                    std::lock_guard<std::mutex> lock_b1(hb1->mutex);
                                    auto& aux_b1 = get_or_init_aux(*hb1);
                                    update_corr_dense(
                                        *hb1, aux_b1, eng->pb_scratch.data(), static_cast<std::size_t>(eng->n_B),
                                        eng->qb_guide_scratch.data(), static_cast<std::size_t>(eng->n_B), 0.0, true
                                    );
                                    vb = decode_viterbi_support_native(
                                        *hb1->model, hb1->guide_no_error_log_const, hb1->guide_toggle_logodds,
                                        syndrome_b, viterbi_b_k, viterbi_b_delta, alpha
                                    );
                                }

                                if (vf.ok || vb.ok) {
                                    out_vit_b_used = 1;
                                    for (int j = 0; j < eng->n_B; ++j) {
                                        eng->qb_vit_scratch[j] = std::max(eng->priors_B_base[j], 0.25 * eng->qb_scratch[j]);
                                    }
                                    if (vf.ok && vb.ok) {
                                        for (int c : vf.toggled_orig_cols) {
                                            if (c >= 0 && c < eng->n_B) eng->vit_b_mark[c] |= 1U;
                                        }
                                        for (int c : vb.toggled_orig_cols) {
                                            if (c >= 0 && c < eng->n_B) eng->vit_b_mark[c] |= 2U;
                                        }
                                        for (int c : vf.toggled_orig_cols) {
                                            if (c >= 0 && c < eng->n_B && eng->vit_b_mark[c]) {
                                                eng->qb_vit_scratch[c] = (eng->vit_b_mark[c] == 3U) ? 0.98 : 0.50;
                                                eng->vit_b_mark[c] = 0U;
                                            }
                                        }
                                        for (int c : vb.toggled_orig_cols) {
                                            if (c >= 0 && c < eng->n_B && eng->vit_b_mark[c]) {
                                                eng->qb_vit_scratch[c] = 0.50;
                                                eng->vit_b_mark[c] = 0U;
                                            }
                                        }
                                    } else {
                                        const auto& togs = vf.ok ? vf.toggled_orig_cols : vb.toggled_orig_cols;
                                        for (int c : togs) {
                                            if (c >= 0 && c < eng->n_B) eng->qb_vit_scratch[c] = 0.95;
                                        }
                                    }
                                    eng->map_b_to_a(eng->qb_vit_scratch.data(), eng->pa_vit_scratch.data());

                                    eng->bp_A.set_priors_subset(
                                        eng->pa_given_sb_zero.data(), eng->l_prior_A_sb_zero.data(),
                                        eng->pa_vit_scratch.data(), eng->coupled_cols_A, 2, lf_a_sb0
                                    );
                                    int vt_s0_it = 0;
                                    const int rw_vt = eng->bp_A.run_auto(
                                        use_f32, sa_span.ptr, 1, 1, s0_max_iters, 0.625, true, vt_s0_it,
                                        false, s0_stall, (use_s0 != 0) ? static_cast<float>(s0_margin) : 0.0f
                                    );
                                    const bool selective_vit = (rescue_flags & 128) != 0;
                                    const bool accept_vit = (!selective_vit) || (rw_vt == 0) || (rw_s0_saved > 0 && rw_vt + 2 <= rw_s0_saved);
                                    if (accept_vit) {
                                        pa_use = eng->pa_vit_scratch.data();
                                        bp_a_priors_set = true;
                                        if (use_s0 != 0 && rw_vt == 0) {
                                            double min_abs_vt = std::numeric_limits<double>::infinity();
                                            int w_vt = 0;
                                            LogicalMask hat_vt{};
                                            for (int j = 0; j < eng->n_A; ++j) {
                                                const double pv = eng->bp_A.post[j];
                                                const double ap = std::abs(pv);
                                                if (ap < min_abs_vt) min_abs_vt = ap;
                                                if (pv <= 0.0) {
                                                    ++w_vt;
                                                    const LogicalMask& m = eng->orig_logical_masks[static_cast<std::size_t>(j)];
                                                    for (int l = 0; l < n_logical_limbs; ++l) {
                                                        hat_vt[static_cast<std::size_t>(l)] ^= m[static_cast<std::size_t>(l)];
                                                    }
                                                }
                                            }
                                            if (w_vt <= s0_max_weight && min_abs_vt >= s0_margin) {
                                                out_ok = true;
                                                out_logical = hat_vt;
                                                out_stage = 0;
                                                done = true;
                                            }
                                        }
                                        if (!done) {
                                            int vt_s1_it = 0;
                                            const int rw_s1_vt = eng->bp_A.run_auto(use_f32, sa_span.ptr, 0, 0, 20, 0.625, true, vt_s1_it, false, 0);
                                            if ((fast_f32_flags & 32) && rw_vt > 0 && rw_s1_vt > 0) {
                                                eng->bp_A.build_guide(0, 0.40, 0.25, 1.0 - 1e-4, eng->qa_guide_scratch.data());
                                            } else {
                                                eng->bp_A.build_guide(0, 0.5, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                                            }
                                            eng->prepare_column_log_weights(pa_use, false, is_sb_zero, eng->qa_guide_scratch.data(), 0.0);
                                            DecodeResult r1v_0, r1v_1;
                                            {
                                                std::lock_guard<std::mutex> lock0(h0->mutex);
                                                update_lane(
                                                    *h0, *aux0, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                                    eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                                    eng->qa_guide_scratch.data()
                                                );
                                                r1v_0 = decode_corr_dual_lazy(*h0, *aux0, syndrome, stage1_k, stage1_delta, alpha, 0, 0);
                                            }
                                            out_transitions += r1v_0.stats.transition_evals;
                                            if (r1v_0.ok) {
                                                r1_any_ok = true;
                                                r1_fallback_logical = r1v_0.logical_hat;
                                            }
                                            if (h1 == nullptr) {
                                                if (r1v_0.ok && r1v_0.terminal_log_masses.size() == 1) {
                                                    out_ok = true;
                                                    out_logical = r1v_0.logical_hat;
                                                    out_stage = 1;
                                                    done = true;
                                                }
                                            } else if (r1v_0.ok && r1v_0.terminal_log_masses.size() == 1) {
                                                {
                                                    std::lock_guard<std::mutex> lock1(h1->mutex);
                                                    update_lane(
                                                        *h1, *aux1, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                                        eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                                        eng->qa_guide_scratch.data()
                                                    );
                                                    r1v_1 = decode_corr_dual_lazy(*h1, *aux1, syndrome, stage1_k, stage1_delta, alpha, 0, 0);
                                                }
                                                out_transitions += r1v_1.stats.transition_evals;
                                                const DecodeResult& sel1v = select_lane_second_wins(r1v_0, r1v_1) ? r1v_1 : r1v_0;
                                                if (sel1v.ok) {
                                                    r1_any_ok = true;
                                                    r1_fallback_logical = sel1v.logical_hat;
                                                }
                                                if (sel1v.ok && unique_terminal_consensus_native(r1v_0, r1v_1, n_logical_limbs)) {
                                                    out_ok = true;
                                                    out_logical = sel1v.logical_hat;
                                                    out_stage = 1;
                                                    done = true;
                                                }
                                            }
                                            // If Stage 1 STILL disagrees after B-Viterbi, blend soft BP posterior + B-Viterbi posterior
                                            // (50/50 Bayesian model average) so Stage-2 K=8192 is never hard-locked to a wrong B-coset!
                                            if (!done) {
                                                for (int j = 0; j < eng->n_A; ++j) {
                                                    eng->pa_vit_scratch[j] = 0.5 * eng->pa_scratch[j] + 0.5 * eng->pa_vit_scratch[j];
                                                }
                                                bp_a_priors_set = false;
                                                set_bp_a_priors();
                                                eng->prepare_column_log_weights(pa_use, false, is_sb_zero, eng->qa_guide_scratch.data(), 0.0);
                                            }
                                        }
                                    } else {
                                        bp_a_priors_set = false;
                                        set_bp_a_priors();
                                    }
                                }
                            }
                        }

                        if (!done && stage2_k > 0) {
                            if (mode_int > 0 && mode_int != 3 && !eager_rescue && ((rescue_flags & 43) != 0) && !is_sb_zero
                                && (orig_a0_rw > 0 || orig_b_rw > 0)) {
                                int d_a0 = 0, d_b0 = 0;
                                bool d_sbz = false;
                                b_rw = eng->infer_pa_with_rescue(
                                    sa_span.ptr, sb_span.ptr, (mode_int == 1) ? 0 : 1,
                                    std::max(iters_a_pre, 10), std::max(iters_b_sp, 25), 1,
                                    l_ext_clip, 0, use_f32, rescue_flags, relay_legs,
                                    false, false, 0, eng->pa_scratch.data(), d_sbz, d_a0, d_b0
                                );
                                out_b_conv = (b_rw == 0) ? 1 : 0;
                                bp_a_priors_set = false;
                                set_bp_a_priors();
                                eng->prepare_column_log_weights(pa_use, is_base_pa, is_sb_zero, eng->qa_guide_scratch.data(), 0.0);
                            }
                            int s2_iters = 0;
                            bool use_alt_h1_guide = false;
                            if (stage2_sp_guide > 0) {
                                const int rw_a2 = eng->bp_A.run_auto(use_f32, sa_span.ptr, 1, 1, 10, 0.625, true, s2_iters, false, 0);
                                if (rw_a2 == 0) {
                                    if (stage2_sp_guide >= 2) {
                                        eng->bp_A.build_guide(0, 0.40, 0.25, 1.0 - 1e-4, eng->qa_guide_scratch.data());
                                    } else {
                                        eng->bp_A.build_guide(0, 0.75, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                                    }
                                } else {
                                    if (stage2_sp_guide == 3) {
                                        eng->bp_A.build_guide(0, 0.35, 0.25, 1.0 - 2e-4, eng->qa_guide_scratch.data());
                                    } else {
                                        eng->bp_A.build_guide(3, 0.5, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                                    }
                                    if (rescue_flags & 4) {
                                        std::memcpy(
                                            eng->qa_guide_alt_scratch.data(),
                                            eng->qa_guide_scratch.data(),
                                            static_cast<std::size_t>(eng->n_A) * sizeof(double)
                                        );
                                        const int rw_ra2 = eng->bp_A.run_relay_rescue_f32(sa_span.ptr, rw_a2, relay_legs, 24, 2, 0x5252ULL);
                                        if (rw_ra2 == 0 && eng->bp_A.relay_n_conv > 0) {
                                            for (int col : eng->bp_A.relay_sol_toggles[0]) {
                                                if (eng->qa_guide_scratch[col] < 0.85) eng->qa_guide_scratch[col] = 0.85;
                                            }
                                            if (h1 != nullptr) {
                                                use_alt_h1_guide = true;
                                                if (eng->bp_A.relay_n_conv >= 2) {
                                                    for (int col : eng->bp_A.relay_sol_toggles[1]) {
                                                        if (eng->qa_guide_alt_scratch[col] < 0.85) eng->qa_guide_alt_scratch[col] = 0.85;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                eng->bp_A.run_auto(use_f32, sa_span.ptr, 0, 1, 4, 0.625, true, s2_iters, false, 0);
                                eng->bp_A.build_guide(3, 0.5, 0.25, 1.0 - 1e-6, eng->qa_guide_scratch.data());
                            }

                            if (gamma == 0.0) {
                                std::memcpy(eng->g_no_c_scratch.data(), eng->no_c_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                std::memcpy(eng->g_tog_lo_scratch.data(), eng->tog_lo_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                if (use_alt_h1_guide) {
                                    std::memcpy(eng->g_no_c_alt_scratch.data(), eng->no_c_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                    std::memcpy(eng->g_tog_lo_alt_scratch.data(), eng->tog_lo_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                }
                            } else {
                                for (int j = 0; j < eng->n_A; ++j) {
                                    compute_guided_column_weights(
                                        eng->no_c_scratch[j], eng->tog_lo_scratch[j],
                                        eng->qa_guide_scratch[j], gamma,
                                        eng->g_no_c_scratch[j], eng->g_tog_lo_scratch[j]
                                    );
                                    if (use_alt_h1_guide) {
                                        compute_guided_column_weights(
                                            eng->no_c_scratch[j], eng->tog_lo_scratch[j],
                                            eng->qa_guide_alt_scratch[j], gamma,
                                            eng->g_no_c_alt_scratch[j], eng->g_tog_lo_alt_scratch[j]
                                        );
                                    }
                                }
                            }

                            DecodeResult r2_0, r2_1;
                            {
                                std::lock_guard<std::mutex> lock0(h0->mutex);
                                update_lane(
                                    *h0, *aux0, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                    eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(),
                                    eng->qa_guide_scratch.data()
                                );
                                r2_0 = decode_corr_dual_lazy(*h0, *aux0, syndrome, stage2_k, stage2_delta, alpha, 0, score_mode);
                            }
                            out_transitions += r2_0.stats.transition_evals;

                            const DecodeResult* sel2_ptr = &r2_0;
                            if (h1 == nullptr) {
                                out_ok = r2_0.ok;
                                out_logical = r2_0.logical_hat;
                            } else {
                                {
                                    std::lock_guard<std::mutex> lock1(h1->mutex);
                                    const double* h1_gnc = use_alt_h1_guide ? eng->g_no_c_alt_scratch.data() : eng->g_no_c_scratch.data();
                                    const double* h1_gtl = use_alt_h1_guide ? eng->g_tog_lo_alt_scratch.data() : eng->g_tog_lo_scratch.data();
                                    const double* h1_gq = use_alt_h1_guide ? eng->qa_guide_alt_scratch.data() : eng->qa_guide_scratch.data();
                                    update_lane(
                                        *h1, *aux1, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                        h1_gnc, h1_gtl, h1_gq
                                    );
                                    r2_1 = decode_corr_dual_lazy(*h1, *aux1, syndrome, stage2_k, stage2_delta, alpha, 0, score_mode);
                                }
                                out_transitions += r2_1.stats.transition_evals;
                                sel2_ptr = select_lane_second_wins(r2_0, r2_1) ? &r2_1 : &r2_0;
                                out_ok = sel2_ptr->ok;
                                out_logical = sel2_ptr->logical_hat;
                            }

                            // Stage-2 Per-Coset Viterbi + Exact Chain-Rule Joint (A, B) + Coset-Entropy Re-Scoring:
                            // Eliminates shared-B-column double-counting on ambiguous multi-coset Stage-2 shots (< 0.05% of shots)!
                            if (out_ok && (rescue_flags & 16) && mode_int > 0) {
                                const bool lanes_disagree = (h1 != nullptr && r2_0.ok && r2_1.ok && r2_0.logical_hat != r2_1.logical_hat);
                                const bool narrow_gap = (sel2_ptr->terminal_log_masses.size() >= 2 && sel2_ptr->terminal_top_log_mass_gap < 6.0);
                                if (lanes_disagree || narrow_gap) {
                                    const int vit_k = std::min(stage2_k, 2048);
                                    std::map<LogicalMask, std::pair<double, std::vector<int>>> merged_reps;
                                    if (r2_0.ok) {
                                        std::lock_guard<std::mutex> lock0(h0->mutex);
                                        ensure_all_patterns_fresh(*h0, *aux0);
                                        ViterbiSupportResult vr0 = decode_viterbi_support_native(
                                            *h0->model, h0->guide_no_error_log_const, h0->guide_toggle_logodds,
                                            syndrome, vit_k, stage2_delta, alpha, true
                                        );
                                        for (auto& kv : vr0.coset_reps) {
                                            merged_reps[kv.first] = std::move(kv.second);
                                        }
                                    }
                                    if (h1 != nullptr && r2_1.ok) {
                                        std::lock_guard<std::mutex> lock1(h1->mutex);
                                        ensure_all_patterns_fresh(*h1, *aux1);
                                        ViterbiSupportResult vr1 = decode_viterbi_support_native(
                                            *h1->model, h1->guide_no_error_log_const, h1->guide_toggle_logodds,
                                            syndrome, vit_k, stage2_delta, alpha, true
                                        );
                                        for (auto& kv : vr1.coset_reps) {
                                            auto it = merged_reps.find(kv.first);
                                            if (it == merged_reps.end() || kv.second.first > it->second.first) {
                                                merged_reps[kv.first] = std::move(kv.second);
                                            }
                                        }
                                    }
                                    if (merged_reps.size() >= 2) {
                                        bool all_scored = true;
                                        double best_joint_score = -std::numeric_limits<double>::infinity();
                                        LogicalMask best_joint_logical = out_logical;
                                        for (const auto& kv : merged_reps) {
                                            const LogicalMask& lm_coset = kv.first;
                                            const double vit_lm_A = kv.second.first;
                                            const std::vector<int>& tog_A = kv.second.second;
                                            bool valid_j = false;
                                            const double joint_rep_ll = eng->score_joint_chain_coset(
                                                sb_span.ptr, is_sb_zero, tog_A, relay_legs, valid_j
                                            );
                                            if (!valid_j) {
                                                all_scored = false;
                                                break;
                                            }
                                            double coset_sum_A = vit_lm_A;
                                            auto it0 = r2_0.terminal_log_masses.find(lm_coset);
                                            if (it0 != r2_0.terminal_log_masses.end() && it0->second > coset_sum_A) coset_sum_A = it0->second;
                                            if (h1 != nullptr) {
                                                auto it1 = r2_1.terminal_log_masses.find(lm_coset);
                                                if (it1 != r2_1.terminal_log_masses.end() && it1->second > coset_sum_A) coset_sum_A = it1->second;
                                            }
                                            const double ent_bonus = std::max(0.0, coset_sum_A - vit_lm_A);
                                            const double tot_score = joint_rep_ll + ent_bonus;
                                            if (tot_score > best_joint_score) {
                                                best_joint_score = tot_score;
                                                best_joint_logical = lm_coset;
                                            }
                                        }
                                        if (all_scored) {
                                            out_logical = best_joint_logical;
                                        }
                                    }
                                }
                            }

                            // Self-certified zero-oracle `no_path` rescue (0 cost when out_ok == true):
                            // When a BP trapping set mis-guides Stage 2 off the valid syndrome manifold (!out_ok),
                            // re-guide with uncorrupted conditional priors `pa_use` at the exact same K = stage2_k!
                            if (!out_ok) {
                                const double rescue_delta = std::max(stage2_delta, 24.0);
                                std::memcpy(eng->g_no_c_scratch.data(), eng->no_c_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                std::memcpy(eng->g_tog_lo_scratch.data(), eng->tog_lo_scratch.data(), static_cast<std::size_t>(eng->n_A) * sizeof(double));
                                DecodeResult rr_0, rr_1;
                                {
                                    std::lock_guard<std::mutex> lock0(h0->mutex);
                                    update_lane(
                                        *h0, *aux0, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                        eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(), pa_use
                                    );
                                    rr_0 = decode_corr_dual_lazy(*h0, *aux0, syndrome, stage2_k, rescue_delta, alpha, 0, score_mode);
                                }
                                out_transitions += rr_0.stats.transition_evals;
                                if (h1 == nullptr) {
                                    out_ok = rr_0.ok;
                                    out_logical = rr_0.logical_hat;
                                } else {
                                    {
                                        std::lock_guard<std::mutex> lock1(h1->mutex);
                                        update_lane(
                                            *h1, *aux1, eng->no_c_scratch.data(), eng->tog_lo_scratch.data(),
                                            eng->g_no_c_scratch.data(), eng->g_tog_lo_scratch.data(), pa_use
                                        );
                                        rr_1 = decode_corr_dual_lazy(*h1, *aux1, syndrome, stage2_k, rescue_delta, alpha, 0, score_mode);
                                    }
                                    out_transitions += rr_1.stats.transition_evals;
                                    const DecodeResult& selr = select_lane_second_wins(rr_0, rr_1) ? rr_1 : rr_0;
                                    out_ok = selr.ok;
                                    out_logical = selr.logical_hat;
                                }
                                if (!out_ok && r1_any_ok) {
                                    out_ok = true;
                                    out_logical = r1_fallback_logical;
                                }
                            }
                            out_stage = 2;
                        }
                    }
                }
                wall_s = now_seconds() - t0;
            } catch (...) {
                failure = std::current_exception();
            }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);

        PyObject* hat_obj = nullptr;
        if (out_ok) {
            hat_obj = logical_to_pylong(out_logical, n_logical_limbs);
            if (!hat_obj) return nullptr;
        } else {
            hat_obj = PyLong_FromLong(-1);
            if (!hat_obj) return nullptr;
        }
        return Py_BuildValue(
            "iNiiiKd",
            out_ok ? 1 : 0,
            hat_obj,
            out_stage,
            out_b_conv,
            out_vit_b_used,
            static_cast<unsigned long long>(out_transitions),
            wall_s
        );
    } catch (const std::exception& err) {
        PyErr_SetString(PyExc_ValueError, err.what());
        return nullptr;
    }
}

PyMethodDef corr_xz_methods[] = {
    {"make_guided_model", py_make_corr_guided_model, METH_VARARGS, "Create private dual-weight dense guide model with FastHandleAux cleanup."},
    {"decode_corr_guided", py_decode_corr_guided, METH_VARARGS, "Single-pass dynamic physical + guided Dual-Weight Frontier decode."},
    {"decode_viterbi_toggles", py_decode_viterbi_toggles, METH_VARARGS, "Backtracked Viterbi Frontier support solver for opposite-sector non-converged syndromes."},
    {"make_coupled_bp_engine", py_make_coupled_bp_engine, METH_VARARGS, "Create native coupled X<->Z Bayes + resumable BP engine."},
    {"coupled_infer_pa", py_coupled_infer_pa, METH_VARARGS, "Run one-way or echo-free two-way X<->Z Bayesian prior conditioning in C++."},
    {"coupled_map_b_to_a", py_coupled_map_b_to_a, METH_VARARGS, "Map custom opposite-sector beliefs q_B to conditional priors P_A(.|q_B)."},
    {"coupled_guide_a", py_coupled_guide_a, METH_VARARGS, "Run target-sector BP with dynamic priors P_A and write dense guide probabilities Q_A."},
    {"coupled_bp_solve_a", py_coupled_bp_solve_a, METH_VARARGS, "Run target-sector BP, write dense guide Q_A, and return converged support + min |LLR| margin."},
    {"coupled_guide_b", py_coupled_guide_b, METH_VARARGS, "Run opposite-sector BP with dynamic priors P_B and write dense guide probabilities Q_B."},
    {"decode_coupled_shot_fast", py_decode_coupled_shot_fast, METH_VARARGS, "Zero-GIL fused C++ coupled X<->Z shot solver (infer_pa + Stage 0 + Stage 1 + Stage 2)."},
    {nullptr, nullptr, 0, nullptr}
};

} // namespace

PyMODINIT_FUNC PyInit__correlated_xz_frontier_native(void) {
    module.m_name = "_correlated_xz_frontier_native";
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddFunctions(result, dw_guided_methods) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    if (result && PyModule_AddFunctions(result, corr_xz_methods) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
