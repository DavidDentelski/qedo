// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Modified 2026-12-24 for QEDO. Share the dense model and dual-weight helpers.
#include "_frontier_fast_native.cpp"

#include <cstring>

namespace {

inline void compute_guided_column_weights(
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
    const double llr_q = std::log(q) - std::log1p(-q);
    const double llr_g = (1.0 - gamma) * phys_tog_lo + gamma * llr_q;
    out_tog_lo = llr_g;
    if (llr_g > 0.0) {
        out_no_const = -llr_g - std::log1p(std::exp(-llr_g));
    } else {
        out_no_const = -std::log1p(std::exp(llr_g));
    }
}

struct DualGuidedModel {
    std::unique_ptr<NativeModel> model;
    std::mutex mutex;
    std::vector<double> even;
    std::vector<double> odd;
    std::vector<double> base_guide_no_error_log_const;
    std::vector<double> base_guide_toggle_logodds;
    std::vector<double> guide_no_error_log_const;
    std::vector<double> guide_toggle_logodds;
};

DualGuidedModel* guided_from_capsule(PyObject* capsule) {
    auto* pointer = static_cast<DualGuidedModel*>(PyCapsule_GetPointer(capsule, "dw_guided_dense_model"));
    if (pointer == nullptr) throw std::runtime_error("Invalid dual dense guided model capsule");
    return pointer;
}

void guided_destructor(PyObject* capsule) {
    void* raw = PyCapsule_GetPointer(capsule, "dw_guided_dense_model");
    if (raw != nullptr) {
        delete static_cast<DualGuidedModel*>(raw);
    } else {
        PyErr_Clear();
    }
}

PyObject* py_make_guided_model(PyObject*, PyObject* args) {
    PyObject* spec = nullptr;
    if (!PyArg_ParseTuple(args, "O", &spec)) return nullptr;
    try {
        auto handle = std::make_unique<DualGuidedModel>();
        handle->model = parse_model(spec);
        auto& model = *handle->model;
        if (!model.overlap_cache_ready) populate_native_model_overlap_cache(model);
        for (const auto& column : model.columns) {
            for (const auto* terms : {&column.before_terms, &column.after_terms})
                for (const auto& term : *terms)
                    if ((column.toggle_detector[term.limb] & term.bit) != term.bit)
                        throw std::runtime_error("Independent guide cannot update untouched-row potentials");
        }
        handle->even.resize(model.num_detectors);
        handle->odd.resize(model.num_detectors);
        const std::size_t n_cols = model.columns.size();
        handle->base_guide_no_error_log_const.resize(n_cols);
        handle->base_guide_toggle_logodds.resize(n_cols);
        for (std::size_t i = 0; i < n_cols; ++i) {
            handle->base_guide_no_error_log_const[i] = model.columns[i].no_error_log_const;
            handle->base_guide_toggle_logodds[i] = model.columns[i].toggle_logodds;
        }
        handle->guide_no_error_log_const = handle->base_guide_no_error_log_const;
        handle->guide_toggle_logodds = handle->base_guide_toggle_logodds;
        return PyCapsule_New(handle.release(), "dw_guided_dense_model", guided_destructor);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

} // namespace
