// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Modified 2026-12-24 for QEDO. Retain the shared model and frontier primitives.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#ifndef __builtin_expect
#define __builtin_expect(expr, expected) (expr)
#endif
#ifndef __builtin_prefetch
#define __builtin_prefetch(...) ((void)0)
#endif
static inline int __builtin_ctz(unsigned int mask) noexcept {
    unsigned long idx = 0;
    return _BitScanForward(&idx, mask) ? static_cast<int>(idx) : 32;
}
static inline int __builtin_ctzll(unsigned long long mask) noexcept {
    unsigned long idx = 0;
    return _BitScanForward64(&idx, mask) ? static_cast<int>(idx) : 64;
}
static inline int __builtin_popcountll(unsigned long long mask) noexcept {
    return static_cast<int>(__popcnt64(mask));
}
static inline int __builtin_parityll(unsigned long long mask) noexcept {
    return static_cast<int>(__popcnt64(mask) & 1ULL);
}
#endif

namespace {

constexpr int kMaxLimbs = 768;
constexpr int kMaxLogicalLimbs = 16;
// Keep the common active-boundary state in a fixed-size value type. Twelve
// limbs cover up to 768 simultaneously active checks in stack-allocated
// compact keys. Older internal identifiers retain "active4" for ABI parity;
// actual capacity is governed by kCompactLimbs.
// Modified 2026-12-17 for full-detector BB288. Keep the column and key capacities aligned.
constexpr int kCompactLimbs = 12;
// Modified 2026-12-17. Keep fewer legacy table entries inline. Guided v2 uses block plans.
constexpr int kSmallPatternRows = 2;
constexpr std::size_t kSmallPatternTableSize = 1ULL << kSmallPatternRows;
constexpr std::size_t kLinearMergeLimit = 4;
constexpr std::size_t kActive4SmallStateStepLimit = 16;
constexpr std::size_t kOnePassPruneMinCandidates = 4096;
std::size_t merge_bucket_count_for(std::size_t expected_candidates) {
    std::size_t count = 32;
    const std::size_t target = expected_candidates * 4 + 16;
    while (count < target) {
        count <<= 1U;
    }
    return count;
}

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

double logaddexp_pair(double a, double b) {
    if (!std::isfinite(a)) return b;
    if (!std::isfinite(b)) return a;
    const double hi = std::max(a, b);
    const double lo = std::min(a, b);
    return hi + std::log1p(std::exp(lo - hi));
}

constexpr std::int64_t kIntMetricNegInf = std::numeric_limits<std::int64_t>::min() / 4;

std::int64_t quantize_metric(double value, int int_metric_scale) {
    if (!std::isfinite(value)) return kIntMetricNegInf;
    const long double scaled = static_cast<long double>(value) * static_cast<long double>(int_metric_scale);
    const long double lo = static_cast<long double>(kIntMetricNegInf + 1);
    const long double hi = static_cast<long double>(std::numeric_limits<std::int64_t>::max() / 4);
    if (scaled <= lo) return kIntMetricNegInf;
    if (scaled >= hi) return std::numeric_limits<std::int64_t>::max() / 4;
    return static_cast<std::int64_t>(std::llround(static_cast<double>(scaled)));
}

bool native_collect_state_trace_enabled() {
    const char* raw = std::getenv("FRONTIERK_NATIVE_COLLECT_STATE_TRACE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool one_pass_prune_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_ONE_PASS_PRUNE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

std::size_t one_pass_prune_min_candidates() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_ONE_PASS_PRUNE_MIN");
    if (raw == nullptr) return kOnePassPruneMinCandidates;
    try {
        return std::max<std::size_t>(1U, static_cast<std::size_t>(std::stoul(std::string(raw))));
    } catch (...) {
        return kOnePassPruneMinCandidates;
    }
}

bool final_prune_sort_disabled() {
    const char* force_sort_raw = std::getenv("FRONTIERFAST_NATIVE_ENABLE_FINAL_PRUNE_SORT");
    if (force_sort_raw != nullptr) {
        const std::string force_value(force_sort_raw);
        if (force_value == "1" || force_value == "true" || force_value == "on" || force_value == "yes") {
            return false;
        }
    }
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_FINAL_PRUNE_SORT");
    if (raw == nullptr) return true;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool close_empty_split_merge_disabled() {
    const char* enable_raw = std::getenv("FRONTIERFAST_NATIVE_ENABLE_CLOSE_EMPTY_SPLIT_MERGE");
    if (enable_raw == nullptr) return true;
    const std::string enable_value(enable_raw);
    if (!(enable_value == "1" || enable_value == "true" || enable_value == "on" || enable_value == "yes")) {
        return true;
    }
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_CLOSE_EMPTY_SPLIT_MERGE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool no_merge_transition_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_NO_MERGE_TRANSITION");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool single_parent_step_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_SINGLE_PARENT_STEP");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool native_profile_enabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_PROFILE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool detector4_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_DETECTOR4");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool compact_logical_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_COMPACT_LOGICAL");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool small_pattern_table_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_SMALL_PATTERN_TABLE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

using LogicalMask = std::array<std::uint64_t, kMaxLogicalLimbs>;

std::uint64_t mix_hash_word(std::uint64_t value);

template <std::size_t LogicalLimbs>
std::array<std::uint64_t, LogicalLimbs> logical_xor(
    const std::array<std::uint64_t, LogicalLimbs>& lhs,
    const LogicalMask& rhs,
    int n_logical_limbs
) {
    std::array<std::uint64_t, LogicalLimbs> out{};
    for (int index = 0; index < n_logical_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        out[limb_index] = lhs[limb_index] ^ rhs[limb_index];
    }
    return out;
}

template <std::size_t LogicalLimbs>
void logical_xor_inplace(
    std::array<std::uint64_t, LogicalLimbs>& lhs,
    const LogicalMask& rhs,
    int n_logical_limbs
) {
    for (int index = 0; index < n_logical_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        lhs[limb_index] ^= rhs[limb_index];
    }
}

template <std::size_t LogicalLimbs>
bool logical_equal_limited(
    const std::array<std::uint64_t, LogicalLimbs>& lhs,
    const std::array<std::uint64_t, LogicalLimbs>& rhs,
    int n_logical_limbs
) {
    for (int index = 0; index < n_logical_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        if (lhs[limb_index] != rhs[limb_index]) return false;
    }
    return true;
}

template <std::size_t LogicalLimbs>
bool logical_less_limited(
    const std::array<std::uint64_t, LogicalLimbs>& lhs,
    const std::array<std::uint64_t, LogicalLimbs>& rhs,
    int n_logical_limbs
) {
    for (int index = 0; index < n_logical_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        if (lhs[limb_index] != rhs[limb_index]) {
            return lhs[limb_index] < rhs[limb_index];
        }
    }
    return false;
}

template <std::size_t LogicalLimbs>
std::size_t hash_logical(const std::array<std::uint64_t, LogicalLimbs>& logical, int n_logical_limbs) {
    std::uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int index = 0; index < n_logical_limbs; ++index) {
        const std::uint64_t value = mix_hash_word(logical[static_cast<std::size_t>(index)]);
        h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<std::size_t>(h);
}

struct Key {
    std::array<std::uint64_t, kMaxLimbs> det;
    LogicalMask logical{};
};

struct KeyLess {
    int n_limbs = 0;

    bool operator()(const Key& lhs, const Key& rhs) const {
        if (lhs.logical != rhs.logical) return lhs.logical < rhs.logical;
        for (int index = n_limbs - 1; index >= 0; --index) {
            if (lhs.det[static_cast<std::size_t>(index)] != rhs.det[static_cast<std::size_t>(index)]) {
                return lhs.det[static_cast<std::size_t>(index)] < rhs.det[static_cast<std::size_t>(index)];
            }
        }
        return false;
    }
};

struct KeyEqual {
    int n_limbs = 0;

    bool operator()(const Key& lhs, const Key& rhs) const {
        if (lhs.logical != rhs.logical) return false;
        for (int index = 0; index < n_limbs; ++index) {
            if (lhs.det[static_cast<std::size_t>(index)] != rhs.det[static_cast<std::size_t>(index)]) {
                return false;
            }
        }
        return true;
    }
};

bool det_zero(const Key& key, int n_limbs) {
    for (int index = 0; index < n_limbs; ++index) {
        if (key.det[static_cast<std::size_t>(index)] != 0) return false;
    }
    return true;
}

struct RowTerm {
    int limb = 0;
    int active4_slot = -1;
    std::uint64_t bit = 0;
    double parity = 0.0;
    std::int64_t parity_s1024 = 0;
};

struct LocalPatternTable {
    bool enabled = false;
    bool small_enabled = false;
    int row_count = 0;
    std::array<RowTerm, 12> rows{};
    std::array<double, kSmallPatternTableSize> no_delta_small{};
    std::array<double, kSmallPatternTableSize> toggle_delta_small{};
    std::array<std::int64_t, kSmallPatternTableSize> no_delta_small_s1024{};
    std::array<std::int64_t, kSmallPatternTableSize> toggle_delta_small_s1024{};
    std::vector<double> no_delta;
    std::vector<double> toggle_delta;
    std::vector<std::int64_t> no_delta_s1024;
    std::vector<std::int64_t> toggle_delta_s1024;
};

// Binary column masks only need the detector limbs present in this model.
// State keys keep their fixed-capacity representation and large-model support.
// Keep a full-capacity mode for allocation-only matched benchmarks.
std::size_t column_limb_capacity(int n_limbs) {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_SIZED_COLUMNS");
    if (raw != nullptr) {
        const std::string value(raw);
        if (value == "1" || value == "true" || value == "on" || value == "yes") {
            return kMaxLimbs;
        }
    }
    return static_cast<std::size_t>(n_limbs);
}

bool overlap_cache_disabled() {
    const char* raw = std::getenv("FRONTIERFAST_NATIVE_DISABLE_OVERLAP_CACHE");
    if (raw == nullptr) return false;
    const std::string value(raw);
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

template <typename T>
class ColumnArray {
public:
    explicit ColumnArray(std::size_t size = 0) : values_(size, T{}) {}
    void swap(ColumnArray& other) noexcept { values_.swap(other.values_); }

    T& operator[](std::size_t index) { return values_[index]; }
    const T& operator[](std::size_t index) const { return values_[index]; }
    std::size_t size() const { return values_.size(); }
    auto begin() { return values_.begin(); }
    auto begin() const { return values_.begin(); }
    void fill(T value) { std::fill(values_.begin(), values_.end(), value); }

    template <std::size_t N>
    ColumnArray& operator=(const std::array<T, N>& source) {
        // Capacity is selected by the model. Copying a padded parser/scratch
        // array must never expand a small column back to kMaxLimbs.
        if (values_.size() > N) throw std::runtime_error("column array source is too short");
        std::copy_n(source.begin(), values_.size(), values_.begin());
        return *this;
    }

private:
    std::vector<T> values_;
};

struct Column {
    explicit Column(std::size_t limb_capacity = 0, bool completion = true)
        : toggle_detector(limb_capacity), active_toggle_detector(limb_capacity),
          close_mask(limb_capacity), active_mask(limb_capacity),
          completion_constraint_active_mask(completion ? limb_capacity : 0),
          completion_constraint_syndrome_mask(completion ? limb_capacity : 0),
          before_slot_by_limb4(limb_capacity), close_nonzero_limbs(limb_capacity),
          active_nonzero_limbs(limb_capacity), toggle_nonzero_limbs(limb_capacity) {}
    int original_column_index = -1;
    double no_error_log_const = 0.0;
    double toggle_logodds = -std::numeric_limits<double>::infinity();
    std::int64_t no_error_log_const_s1024 = 0;
    std::int64_t toggle_logodds_s1024 = kIntMetricNegInf;
    ColumnArray<std::uint64_t> toggle_detector{};
    ColumnArray<std::uint64_t> active_toggle_detector{};
    ColumnArray<std::uint64_t> close_mask{};
    ColumnArray<std::uint64_t> active_mask{};
    ColumnArray<std::uint64_t> completion_constraint_active_mask{};
    ColumnArray<std::uint64_t> completion_constraint_syndrome_mask{};
    LogicalMask toggle_logical{};
    std::vector<RowTerm> before_terms;
    std::vector<RowTerm> after_terms;
    std::array<int, kCompactLimbs> before_active_limbs4{};
    ColumnArray<int> before_slot_by_limb4{};
    std::array<int, kCompactLimbs> active_before_slots4{};
    std::array<std::uint64_t, kCompactLimbs> active_slot_masks4{};
    std::array<std::uint64_t, kCompactLimbs> active_toggle_slots4{};
    ColumnArray<int> close_nonzero_limbs{};
    ColumnArray<int> active_nonzero_limbs{};
    ColumnArray<int> toggle_nonzero_limbs{};
    int before_active_count4 = 0;
    int close_nonzero_count = 0;
    int active_nonzero_count = 0;
    int toggle_nonzero_count = 0;
    bool no_child_injective4 = false;
    bool active4_no_child_identity = false;
    bool toggle_has_new_active_bit = false;
    LocalPatternTable pattern_table;
    bool sparse_clear_supported = false;
    bool completion_constraint_enabled = false;
};

std::uint64_t mix_hash_word(std::uint64_t value) {
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return value;
}

std::size_t hash_key_for_column(const Key& key, const Column& column, int n_limbs, int n_logical_limbs) {
    std::uint64_t h = static_cast<std::uint64_t>(hash_logical(key.logical, n_logical_limbs));
    if (column.sparse_clear_supported) {
        for (int offset = 0; offset < column.active_nonzero_count; ++offset) {
            const int index = column.active_nonzero_limbs[static_cast<std::size_t>(offset)];
            const std::uint64_t value = mix_hash_word(key.det[static_cast<std::size_t>(index)]);
            h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<std::size_t>(h);
    }
    for (int index = 0; index < n_limbs; ++index) {
        const std::uint64_t value = mix_hash_word(key.det[static_cast<std::size_t>(index)]);
        h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<std::size_t>(h);
}

bool key_equal_for_column(const Key& lhs, const Key& rhs, const Column& column, int n_limbs) {
    if (lhs.logical != rhs.logical) return false;
    if (column.sparse_clear_supported) {
        for (int offset = 0; offset < column.active_nonzero_count; ++offset) {
            const int index = column.active_nonzero_limbs[static_cast<std::size_t>(offset)];
            if (lhs.det[static_cast<std::size_t>(index)] != rhs.det[static_cast<std::size_t>(index)]) {
                return false;
            }
        }
        return true;
    }
    for (int index = 0; index < n_limbs; ++index) {
        if (lhs.det[static_cast<std::size_t>(index)] != rhs.det[static_cast<std::size_t>(index)]) {
            return false;
        }
    }
    return true;
}

struct State {
    Key key;
    double logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
};

struct Candidate {
    Key key;
    double logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
};

struct NativeModel {
    int num_detectors = 0;
    int num_observables = 0;
    int n_limbs = 0;
    int n_logical_limbs = 0;
    bool collect_phase_timing = false;
    bool force_full_key = false;
    bool active4_supported = true;
    int max_active_limbs = 0;
    bool has_completion_constraints = false;
    std::vector<Column> columns;
    // Immutable source-model incidence and priors for repeated overlap1 builds.
    // Reduced per-shot models leave these empty: they are only decoded, never
    // used as a new source for candidate selection.
    bool overlap_cache_ready = false;
    std::vector<std::vector<int>> overlap_detector_columns;
    std::vector<std::vector<int>> overlap_column_rows;
    std::vector<double> overlap_column_probabilities;
};

void populate_native_model_overlap_cache(NativeModel& model);

struct DecodeStats {
    int processed_columns = 0;
    std::uint64_t transition_evals = 0;
    std::uint64_t max_pre_prune_state_count = 0;
    std::uint64_t max_post_prune_state_count = 0;
    std::uint64_t sum_pre_prune_state_count = 0;
    std::uint64_t sum_post_prune_state_count = 0;
    bool collect_state_trace = native_collect_state_trace_enabled();
    std::vector<std::uint32_t> post_prune_state_count_by_column;
    int no_path_count = 0;
    double transition_time_s = 0.0;
    double merge_time_s = 0.0;
    double prune_time_s = 0.0;
    double total_time_s = 0.0;
    std::uint64_t profile_no_merge_transition_columns = 0;
    std::uint64_t profile_split_merge_columns = 0;
    std::uint64_t profile_generic_merge_columns = 0;
    std::uint64_t profile_emit_child_calls = 0;
    std::uint64_t profile_merge_duplicate_count = 0;
    std::uint64_t profile_hash_probe_total = 0;
    std::uint64_t profile_hash_probe_max = 0;
    std::uint64_t profile_score_evals = 0;
    std::uint64_t profile_nth_element_calls = 0;
};

struct TruthPathTraceEntry {
    int column_index = -1;
    int original_column_index = -1;
    int active_width = 0;
    std::uint64_t candidate_count = 0;
    std::uint64_t gap_survivor_count = 0;
    std::uint64_t post_cap_count = 0;
    bool cap_active = false;
    bool truth_alive_before = false;
    bool truth_candidate_present = false;
    std::uint64_t truth_rank = 0;
    double truth_score_gap = std::numeric_limits<double>::quiet_NaN();
    bool truth_passed_gap = false;
    bool truth_retained = false;
    std::string truth_prune_reason;
};

struct FrozenShiftProbeEntry {
    std::uint64_t probe_id = 0;
    int column_index = -1;
    int original_column_index = -1;
    int active_width = 0;
    std::uint64_t candidate_count = 0;
    std::uint64_t gap_survivor_count = 0;
    std::uint64_t post_cap_count = 0;
    bool cap_active = false;
    bool truth_alive_before = false;
    bool target_valid = false;
    bool source_present = false;
    bool candidate_present = false;
    std::uint64_t source_rank = 0;
    std::uint64_t candidate_rank = 0;
    double source_score = std::numeric_limits<double>::quiet_NaN();
    double candidate_score = std::numeric_limits<double>::quiet_NaN();
    double source_logmass = std::numeric_limits<double>::quiet_NaN();
    double candidate_logmass = std::numeric_limits<double>::quiet_NaN();
    double source_future_score = std::numeric_limits<double>::quiet_NaN();
    double candidate_future_score = std::numeric_limits<double>::quiet_NaN();
    double score_advantage = std::numeric_limits<double>::quiet_NaN();
    double logmass_advantage = std::numeric_limits<double>::quiet_NaN();
    double future_score_advantage = std::numeric_limits<double>::quiet_NaN();
    double source_score_gap = std::numeric_limits<double>::quiet_NaN();
    bool outranks_source = false;
    bool source_passed_gap = false;
    bool candidate_passed_gap = false;
    bool source_retained = false;
    bool candidate_retained = false;
};

void record_post_prune_state_count(DecodeStats& stats, std::uint64_t post_count) {
    stats.max_post_prune_state_count = std::max(stats.max_post_prune_state_count, post_count);
    stats.sum_post_prune_state_count += post_count;
    if (stats.collect_state_trace) {
        const std::uint64_t capped = std::min<std::uint64_t>(
            post_count,
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())
        );
        stats.post_prune_state_count_by_column.push_back(static_cast<std::uint32_t>(capped));
    }
}

struct DecodeResult {
    bool ok = false;
    LogicalMask logical_hat{};
    double log_evidence = -std::numeric_limits<double>::infinity();
    std::map<LogicalMask, double> terminal_log_masses;
    double terminal_top_log_mass_gap = std::numeric_limits<double>::quiet_NaN();
    DecodeStats stats;
    bool truth_trace_available = false;
    bool truth_path_alive_terminal = false;
    std::string truth_first_prune_reason;
    int truth_first_prune_column = -1;
    int truth_first_prune_original_column = -1;
    std::uint64_t truth_first_prune_rank = 0;
    double truth_first_prune_score_gap = std::numeric_limits<double>::quiet_NaN();
    std::uint64_t truth_max_rank_while_alive = 0;
    double truth_max_score_gap_while_alive = std::numeric_limits<double>::quiet_NaN();
    int truth_rank_max_column = -1;
    int truth_rank_max_original_column = -1;
    std::uint64_t cap_activation_count = 0;
    int first_cap_activation_column = -1;
    int first_cap_activation_original_column = -1;
    std::uint64_t max_gap_survivor_count = 0;
    std::uint64_t gap_prune_activation_count = 0;
    std::uint64_t gap_pruned_state_count_total = 0;
    std::uint64_t max_gap_pruned_state_count = 0;
    int first_gap_prune_column = -1;
    int first_gap_prune_original_column = -1;
    std::uint64_t max_candidate_count = 0;
    std::vector<TruthPathTraceEntry> truth_path_trace;
    bool frozen_shift_probe_available = false;
    std::vector<FrozenShiftProbeEntry> frozen_shift_probe;
};

PyObject* get_item(PyObject* dict, const char* name) {
    PyObject* value = PyDict_GetItemString(dict, name);
    if (value == nullptr) {
        throw std::runtime_error(std::string("missing native model field: ") + name);
    }
    return value;
}

long as_long(PyObject* obj, const char* name) {
    long value = PyLong_AsLong(obj);
    if (PyErr_Occurred()) {
        throw std::runtime_error(std::string("invalid integer field: ") + name);
    }
    return value;
}

unsigned long long as_ull(PyObject* obj, const char* name) {
    unsigned long long value = PyLong_AsUnsignedLongLong(obj);
    if (PyErr_Occurred()) {
        throw std::runtime_error(std::string("invalid uint64 field: ") + name);
    }
    return value;
}

double as_double(PyObject* obj, const char* name) {
    double value = PyFloat_AsDouble(obj);
    if (PyErr_Occurred()) {
        throw std::runtime_error(std::string("invalid float field: ") + name);
    }
    return value;
}

std::vector<std::uint64_t> parse_u64_list(PyObject* obj, const char* name) {
    PyObject* seq = PySequence_Fast(obj, name);
    if (seq == nullptr) {
        throw std::runtime_error(std::string("invalid sequence field: ") + name);
    }
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(seq);
    std::vector<std::uint64_t> out;
    out.reserve(static_cast<std::size_t>(size));
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t index = 0; index < size; ++index) {
        out.push_back(static_cast<std::uint64_t>(as_ull(items[index], name)));
    }
    Py_DECREF(seq);
    return out;
}

std::vector<double> parse_double_list(PyObject* obj, const char* name) {
    PyObject* seq = PySequence_Fast(obj, name);
    if (seq == nullptr) {
        throw std::runtime_error(std::string("invalid sequence field: ") + name);
    }
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(seq);
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(size));
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t index = 0; index < size; ++index) {
        out.push_back(as_double(items[index], name));
    }
    Py_DECREF(seq);
    return out;
}

std::array<std::uint64_t, kMaxLimbs> parse_limbs(PyObject* obj, int n_limbs, const char* name) {
    std::vector<std::uint64_t> values = parse_u64_list(obj, name);
    if (static_cast<int>(values.size()) != n_limbs) {
        throw std::runtime_error(std::string("wrong limb count for field: ") + name);
    }
    std::array<std::uint64_t, kMaxLimbs> out{};
    for (int index = 0; index < n_limbs; ++index) {
        out[static_cast<std::size_t>(index)] = values[static_cast<std::size_t>(index)];
    }
    return out;
}

LogicalMask parse_logical_limbs(PyObject* obj, int n_logical_limbs, const char* name) {
    std::vector<std::uint64_t> values = parse_u64_list(obj, name);
    if (static_cast<int>(values.size()) != n_logical_limbs) {
        throw std::runtime_error(std::string("wrong logical limb count for field: ") + name);
    }
    LogicalMask out{};
    for (int index = 0; index < n_logical_limbs; ++index) {
        out[static_cast<std::size_t>(index)] = values[static_cast<std::size_t>(index)];
    }
    return out;
}

PyObject* logical_to_pylong(const LogicalMask& logical, int n_logical_limbs) {
    PyObject* value = PyLong_FromLong(0);
    if (value == nullptr) return nullptr;
    for (int index = n_logical_limbs - 1; index >= 0; --index) {
        PyObject* shift_amount = PyLong_FromLong(64);
        if (shift_amount == nullptr) {
            Py_DECREF(value);
            return nullptr;
        }
        PyObject* shifted = PyNumber_Lshift(value, shift_amount);
        Py_DECREF(shift_amount);
        Py_DECREF(value);
        if (shifted == nullptr) return nullptr;
        PyObject* limb = PyLong_FromUnsignedLongLong(logical[static_cast<std::size_t>(index)]);
        if (limb == nullptr) {
            Py_DECREF(shifted);
            return nullptr;
        }
        value = PyNumber_Or(shifted, limb);
        Py_DECREF(shifted);
        Py_DECREF(limb);
        if (value == nullptr) return nullptr;
    }
    return value;
}

std::vector<RowTerm> parse_row_terms(PyObject* column_dict, const char* prefix, int n_limbs) {
    const std::string limb_name = std::string(prefix) + "_limbs";
    const std::string bit_name = std::string(prefix) + "_bits";
    const std::string parity_name = std::string(prefix) + "_parity";
    std::vector<std::uint64_t> limbs = parse_u64_list(get_item(column_dict, limb_name.c_str()), limb_name.c_str());
    std::vector<std::uint64_t> bits = parse_u64_list(get_item(column_dict, bit_name.c_str()), bit_name.c_str());
    std::vector<double> parity = parse_double_list(get_item(column_dict, parity_name.c_str()), parity_name.c_str());
    if (limbs.size() != bits.size() || limbs.size() != parity.size()) {
        throw std::runtime_error("row-term arrays have mismatched lengths");
    }
    std::vector<RowTerm> out;
    out.reserve(limbs.size());
    for (std::size_t index = 0; index < limbs.size(); ++index) {
        if (limbs[index] >= static_cast<std::uint64_t>(n_limbs)) {
            throw std::runtime_error("row-term limb is outside the model detector limbs");
        }
        RowTerm term;
        term.limb = static_cast<int>(limbs[index]);
        term.bit = bits[index];
        term.parity = parity[index];
        term.parity_s1024 = quantize_metric(term.parity, 1024);
        out.push_back(term);
    }
    return out;
}

template <typename Values, typename Indices>
int fill_nonzero_limbs(
    const Values& values,
    int n_limbs,
    Indices& out
) {
    int count = 0;
    for (int index = 0; index < n_limbs; ++index) {
        if (values[static_cast<std::size_t>(index)] != 0) {
            out[static_cast<std::size_t>(count)] = index;
            count += 1;
        }
    }
    return count;
}

// Build each pattern from its lower-row prefix, preserving exactly the
// legacy sorted-row order and all floating-point additions/subtractions.
template <typename Before, typename After>
void fill_local_pattern_values(LocalPatternTable& table, const Before& before,
                               const After& after, bool integer_metrics) {
    const std::size_t size = std::size_t{1} << table.row_count;
    table.small_enabled = table.row_count <= kSmallPatternRows && !small_pattern_table_disabled();
    if (!table.small_enabled) {
        table.no_delta.resize(size);
        table.toggle_delta.resize(size);
        if (integer_metrics) {
            table.no_delta_s1024.resize(size);
            table.toggle_delta_s1024.resize(size);
        }
    }
    double* no = table.small_enabled ? table.no_delta_small.data() : table.no_delta.data();
    double* toggle = table.small_enabled ? table.toggle_delta_small.data() : table.toggle_delta.data();
    no[0] = 0.0;
    toggle[0] = 0.0;
    for (int row = 0; row < table.row_count; ++row) {
        const std::size_t prefix_count = std::size_t{1} << row;
        for (std::size_t prefix = 0; prefix < prefix_count; ++prefix) {
            no[prefix + prefix_count] = no[prefix] - before[row];
            no[prefix + prefix_count] += after[row];
            toggle[prefix + prefix_count] = toggle[prefix] - before[row];
            toggle[prefix] += after[row];
        }
    }
    if (integer_metrics) {
        auto* no_int = table.small_enabled ? table.no_delta_small_s1024.data() : table.no_delta_s1024.data();
        auto* toggle_int = table.small_enabled ? table.toggle_delta_small_s1024.data() : table.toggle_delta_s1024.data();
        for (std::size_t pattern = 0; pattern < size; ++pattern) {
            no_int[pattern] = quantize_metric(no[pattern], 1024);
            toggle_int[pattern] = quantize_metric(toggle[pattern], 1024);
        }
    }
}

LocalPatternTable compile_local_pattern_table_legacy(
    const std::vector<RowTerm>& before_terms,
    const std::vector<RowTerm>& after_terms,
    bool integer_metrics = true
) {
    LocalPatternTable table;
    std::map<std::pair<int, std::uint64_t>, std::pair<double, double>> weights;
    for (const RowTerm& term : before_terms) {
        weights[{term.limb, term.bit}].first += term.parity;
    }
    for (const RowTerm& term : after_terms) {
        weights[{term.limb, term.bit}].second += term.parity;
    }
    if (weights.empty() || weights.size() > 12) {
        return table;
    }
    table.enabled = true;
    table.row_count = static_cast<int>(weights.size());
    std::vector<double> before_weights;
    std::vector<double> after_weights;
    before_weights.reserve(weights.size());
    after_weights.reserve(weights.size());
    std::size_t row_index = 0;
    for (const auto& item : weights) {
        RowTerm term;
        term.limb = item.first.first;
        term.active4_slot = -1;
        term.bit = item.first.second;
        term.parity = 0.0;
        term.parity_s1024 = 0;
        table.rows[row_index] = term;
        before_weights.push_back(item.second.first);
        after_weights.push_back(item.second.second);
        row_index += 1U;
    }

    fill_local_pattern_values(table, before_weights, after_weights, integer_metrics);
    return table;
}

LocalPatternTable compile_local_pattern_table(
    const std::vector<RowTerm>& before_terms,
    const std::vector<RowTerm>& after_terms,
    bool integer_metrics = true
) {
    // The enabled pattern table supports at most 12 unique detector bits.
    // Preserve the legacy per-key accumulation order before sorting records
    // into exactly the std::map lexicographic order used by pattern indices.
    struct WeightRecord {
        std::pair<int, std::uint64_t> key{};
        double before = 0.0;
        double after = 0.0;
    };
    std::array<WeightRecord, 12> records{};
    std::size_t count = 0;
    auto accumulate = [&](const RowTerm& term, bool before) {
        const std::pair<int, std::uint64_t> key{term.limb, term.bit};
        std::size_t index = 0;
        while (index < count && records[index].key != key) ++index;
        if (index == count) {
            if (count == records.size()) return false;
            records[count].key = key;
            ++count;
        }
        if (before) records[index].before += term.parity;
        else records[index].after += term.parity;
        return true;
    };
    for (const RowTerm& term : before_terms) {
        if (!accumulate(term, true)) {
            return compile_local_pattern_table_legacy(before_terms, after_terms, integer_metrics);
        }
    }
    for (const RowTerm& term : after_terms) {
        if (!accumulate(term, false)) {
            return compile_local_pattern_table_legacy(before_terms, after_terms, integer_metrics);
        }
    }
    LocalPatternTable table;
    if (count == 0) return table;
    std::sort(records.begin(), records.begin() + count,
              [](const WeightRecord& left, const WeightRecord& right) {
                  return left.key < right.key;
              });
    table.enabled = true;
    table.row_count = static_cast<int>(count);
    std::array<double, 12> before_weights{};
    std::array<double, 12> after_weights{};
    for (std::size_t index = 0; index < count; ++index) {
        RowTerm term;
        term.limb = records[index].key.first;
        term.active4_slot = -1;
        term.bit = records[index].key.second;
        term.parity = 0.0;
        term.parity_s1024 = 0;
        table.rows[index] = term;
        before_weights[index] = records[index].before;
        after_weights[index] = records[index].after;
    }

    fill_local_pattern_values(table, before_weights, after_weights, integer_metrics);
    return table;
}

double local_pattern_no_delta(const LocalPatternTable& table, std::size_t pattern) {
    return table.small_enabled ? table.no_delta_small[pattern] : table.no_delta[pattern];
}

double local_pattern_toggle_delta(const LocalPatternTable& table, std::size_t pattern) {
    return table.small_enabled ? table.toggle_delta_small[pattern] : table.toggle_delta[pattern];
}

std::unique_ptr<NativeModel> parse_model(PyObject* spec) {
    if (!PyDict_Check(spec)) {
        throw std::runtime_error("native model spec must be a dict");
    }
    auto model = std::make_unique<NativeModel>();
    model->num_detectors = static_cast<int>(as_long(get_item(spec, "num_detectors"), "num_detectors"));
    model->num_observables = static_cast<int>(as_long(get_item(spec, "num_observables"), "num_observables"));
    model->n_limbs = static_cast<int>(as_long(get_item(spec, "n_limbs"), "n_limbs"));
    model->n_logical_limbs = static_cast<int>(as_long(get_item(spec, "n_logical_limbs"), "n_logical_limbs"));
    PyObject* collect_phase_timing_obj = PyDict_GetItemString(spec, "collect_phase_timing");
    if (collect_phase_timing_obj != nullptr) {
        const int truth_value = PyObject_IsTrue(collect_phase_timing_obj);
        if (truth_value < 0) {
            throw std::runtime_error("invalid bool field: collect_phase_timing");
        }
        model->collect_phase_timing = truth_value != 0;
    }
    PyObject* force_full_key_obj = PyDict_GetItemString(spec, "force_full_key");
    if (force_full_key_obj != nullptr) {
        const int truth_value = PyObject_IsTrue(force_full_key_obj);
        if (truth_value < 0) {
            throw std::runtime_error("invalid bool field: force_full_key");
        }
        model->force_full_key = truth_value != 0;
    }
    if (model->num_detectors < 0 || model->num_observables <= 0) {
        throw std::runtime_error("invalid detector or observable count for binary sweep");
    }
    if (model->n_limbs <= 0 || model->n_limbs > kMaxLimbs) {
        throw std::runtime_error("native model limb count is unsupported");
    }
    if (model->n_logical_limbs <= 0 || model->n_logical_limbs > kMaxLogicalLimbs) {
        throw std::runtime_error("native model logical limb count is unsupported");
    }
    PyObject* columns_obj = get_item(spec, "columns");
    PyObject* columns_seq = PySequence_Fast(columns_obj, "columns must be a sequence");
    if (columns_seq == nullptr) {
        throw std::runtime_error("columns must be a sequence");
    }
    const Py_ssize_t column_count = PySequence_Fast_GET_SIZE(columns_seq);
    model->columns.reserve(static_cast<std::size_t>(column_count));
    PyObject** items = PySequence_Fast_ITEMS(columns_seq);
    const std::size_t limb_capacity = column_limb_capacity(model->n_limbs);
    std::array<std::uint64_t, kMaxLimbs> previous_active{};
    for (Py_ssize_t column_index = 0; column_index < column_count; ++column_index) {
        PyObject* column_dict = items[column_index];
        if (!PyDict_Check(column_dict)) {
            Py_DECREF(columns_seq);
            throw std::runtime_error("native column spec must be a dict");
        }
        PyObject* completion_active_obj = PyDict_GetItemString(
            column_dict,
            "completion_constraint_active_limbs"
        );
        PyObject* completion_syndrome_obj = PyDict_GetItemString(
            column_dict,
            "completion_constraint_syndrome_limbs"
        );
        if ((completion_active_obj == nullptr) != (completion_syndrome_obj == nullptr)) {
            Py_DECREF(columns_seq);
            throw std::runtime_error("completion constraint masks must be provided together");
        }
        Column column(limb_capacity, completion_active_obj != nullptr);
        PyObject* original_column_index_obj = PyDict_GetItemString(column_dict, "original_column_index");
        column.original_column_index = (
            original_column_index_obj == nullptr
            ? static_cast<int>(column_index)
            : static_cast<int>(as_long(original_column_index_obj, "original_column_index"))
        );
        column.no_error_log_const = as_double(get_item(column_dict, "no_error_log_const"), "no_error_log_const");
        column.toggle_logodds = as_double(get_item(column_dict, "toggle_logodds"), "toggle_logodds");
        column.no_error_log_const_s1024 = quantize_metric(column.no_error_log_const, 1024);
        column.toggle_logodds_s1024 = quantize_metric(column.toggle_logodds, 1024);
        column.toggle_logical =
            parse_logical_limbs(get_item(column_dict, "toggle_logical_limbs"), model->n_logical_limbs, "toggle_logical_limbs");
        column.toggle_detector = parse_limbs(get_item(column_dict, "toggle_detector_limbs"), model->n_limbs, "toggle_detector_limbs");
        column.close_mask = parse_limbs(get_item(column_dict, "close_limbs"), model->n_limbs, "close_limbs");
        column.active_mask = parse_limbs(get_item(column_dict, "active_limbs"), model->n_limbs, "active_limbs");
        if (completion_active_obj != nullptr) {
            column.completion_constraint_active_mask = parse_limbs(
                completion_active_obj,
                model->n_limbs,
                "completion_constraint_active_limbs"
            );
            column.completion_constraint_syndrome_mask = parse_limbs(
                completion_syndrome_obj,
                model->n_limbs,
                "completion_constraint_syndrome_limbs"
            );
            for (int limb = 0; limb < model->n_limbs; ++limb) {
                const std::size_t limb_index = static_cast<std::size_t>(limb);
                if (
                    column.completion_constraint_active_mask[limb_index] != 0
                    || column.completion_constraint_syndrome_mask[limb_index] != 0
                ) {
                    column.completion_constraint_enabled = true;
                    model->has_completion_constraints = true;
                }
            }
        }
        column.before_slot_by_limb4.fill(-1);
        column.active_before_slots4.fill(-1);
        for (int limb = 0; limb < model->n_limbs; ++limb) {
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            column.active_toggle_detector[limb_index] =
                column.toggle_detector[limb_index] & column.active_mask[limb_index];
        }
        column.no_child_injective4 = true;
        column.toggle_has_new_active_bit = false;
        for (int limb = 0; limb < model->n_limbs; ++limb) {
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            if ((previous_active[limb_index] & ~column.active_mask[limb_index]) != 0) {
                column.no_child_injective4 = false;
            }
            if ((column.active_toggle_detector[limb_index] & ~previous_active[limb_index]) != 0) {
                column.toggle_has_new_active_bit = true;
            }
        }
        column.before_terms = parse_row_terms(column_dict, "before", model->n_limbs);
        column.after_terms = parse_row_terms(column_dict, "after", model->n_limbs);
        column.before_active_count4 = 0;
        for (int limb = 0; limb < model->n_limbs; ++limb) {
            if (previous_active[static_cast<std::size_t>(limb)] != 0) {
                if (column.before_active_count4 < kCompactLimbs) {
                    column.before_active_limbs4[static_cast<std::size_t>(column.before_active_count4)] = limb;
                    column.before_slot_by_limb4[static_cast<std::size_t>(limb)] = column.before_active_count4;
                }
                column.before_active_count4 += 1;
            }
        }
        column.close_nonzero_count = fill_nonzero_limbs(
            column.close_mask,
            model->n_limbs,
            column.close_nonzero_limbs
        );
        column.active_nonzero_count = fill_nonzero_limbs(
            column.active_mask,
            model->n_limbs,
            column.active_nonzero_limbs
        );
        column.toggle_nonzero_count = fill_nonzero_limbs(
            column.active_toggle_detector,
            model->n_limbs,
            column.toggle_nonzero_limbs
        );
        for (int slot = 0; slot < column.active_nonzero_count && slot < kCompactLimbs; ++slot) {
            const int limb = column.active_nonzero_limbs[static_cast<std::size_t>(slot)];
            column.active_before_slots4[static_cast<std::size_t>(slot)] =
                column.before_slot_by_limb4[static_cast<std::size_t>(limb)];
            column.active_slot_masks4[static_cast<std::size_t>(slot)] =
                column.active_mask[static_cast<std::size_t>(limb)];
            column.active_toggle_slots4[static_cast<std::size_t>(slot)] =
                column.active_toggle_detector[static_cast<std::size_t>(limb)];
        }
        column.active4_no_child_identity = column.close_nonzero_count == 0
            && column.before_active_count4 == column.active_nonzero_count
            && column.active_nonzero_count <= kCompactLimbs;
        if (column.active4_no_child_identity) {
            for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
                const std::size_t slot_index = static_cast<std::size_t>(slot);
                const int before_slot = column.active_before_slots4[slot_index];
                const int limb = column.active_nonzero_limbs[slot_index];
                if (
                    before_slot != slot
                    || ((previous_active[static_cast<std::size_t>(limb)]
                         & ~column.active_slot_masks4[slot_index]) != 0)
                ) {
                    column.active4_no_child_identity = false;
                    break;
                }
            }
        }
        model->max_active_limbs = std::max(
            model->max_active_limbs,
            std::max(column.before_active_count4, column.active_nonzero_count)
        );
        if (column.before_active_count4 > kCompactLimbs || column.active_nonzero_count > kCompactLimbs) {
            model->active4_supported = false;
        }
        for (RowTerm& term : column.before_terms) {
            term.active4_slot = column.before_slot_by_limb4[static_cast<std::size_t>(term.limb)];
        }
        for (RowTerm& term : column.after_terms) {
            term.active4_slot = column.before_slot_by_limb4[static_cast<std::size_t>(term.limb)];
        }
        // Modified 2026-12-17. The guided v2 path never reads legacy per-column pattern tables.
        if (!PyDict_GetItemString(spec, "gf_paper_skip_legacy_patterns")) {
            column.pattern_table = compile_local_pattern_table(column.before_terms, column.after_terms);
        }
        for (int index = 0; index < column.pattern_table.row_count; ++index) {
            RowTerm& term = column.pattern_table.rows[static_cast<std::size_t>(index)];
            term.active4_slot = column.before_slot_by_limb4[static_cast<std::size_t>(term.limb)];
        }
        column.sparse_clear_supported = true;
        for (int limb = 0; limb < model->n_limbs; ++limb) {
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            const std::uint64_t cleared_by_active =
                previous_active[limb_index] & ~column.active_mask[limb_index];
            if (cleared_by_active != column.close_mask[limb_index]) {
                column.sparse_clear_supported = false;
                break;
            }
        }
        std::copy_n(column.active_mask.begin(), model->n_limbs, previous_active.begin());
        model->columns.push_back(std::move(column));
    }
    Py_DECREF(columns_seq);
    if (!overlap_cache_disabled()) populate_native_model_overlap_cache(*model);
    return model;
}

std::array<std::uint64_t, kMaxLimbs> parse_syndrome_limbs(PyObject* obj, int n_limbs) {
    std::array<std::uint64_t, kMaxLimbs> out{};
    PyObject* seq = PySequence_Fast(obj, "syndrome_limbs");
    if (seq == nullptr) {
        throw std::runtime_error("invalid syndrome limb sequence");
    }
    const Py_ssize_t size = PySequence_Fast_GET_SIZE(seq);
    if (static_cast<int>(size) != n_limbs) {
        Py_DECREF(seq);
        throw std::runtime_error("syndrome limb count does not match native model");
    }
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (int index = 0; index < n_limbs; ++index) {
        out[static_cast<std::size_t>(index)] =
            static_cast<std::uint64_t>(as_ull(items[index], "syndrome_limbs"));
    }
    Py_DECREF(seq);
    return out;
}

double binary_toggle_probability(const Column& column) {
    if (!std::isfinite(column.no_error_log_const) || !std::isfinite(column.toggle_logodds)) {
        return 0.0;
    }
    const double log_p1 = column.no_error_log_const + column.toggle_logodds;
    if (log_p1 <= std::log(std::numeric_limits<double>::min())) {
        return 0.0;
    }
    const double p1 = std::exp(log_p1);
    if (!std::isfinite(p1)) return 1.0;
    return std::min(1.0, std::max(0.0, p1));
}

void populate_native_model_overlap_cache(NativeModel& model) {
    // Include padding bits in the final limb too: direct native callers can
    // supply them, and the legacy overlap scan considered all n_limbs bits.
    model.overlap_detector_columns.resize(static_cast<std::size_t>(model.n_limbs) * 64U);
    model.overlap_column_rows.resize(model.columns.size());
    model.overlap_column_probabilities.resize(model.columns.size());
    for (std::size_t index = 0; index < model.columns.size(); ++index) {
        const Column& column = model.columns[index];
        model.overlap_column_probabilities[index] = binary_toggle_probability(column);
        for (int limb = 0; limb < model.n_limbs; ++limb) {
            std::uint64_t bits = column.toggle_detector[static_cast<std::size_t>(limb)];
            while (bits != 0) {
                const int row = limb * 64 + __builtin_ctzll(bits);
                model.overlap_column_rows[index].push_back(row);
                model.overlap_detector_columns[static_cast<std::size_t>(row)].push_back(static_cast<int>(index));
                bits &= bits - 1;
            }
        }
    }
    model.overlap_cache_ready = true;
}

std::pair<bool, bool> closure_acceptance_sparse(
    const Key& parent_key,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    bool toggle_finite
) {
    bool no_accepted = true;
    bool toggle_accepted = toggle_finite;
    for (int index = 0; index < column.close_nonzero_count; ++index) {
        const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        const std::uint64_t close_mask = column.close_mask[limb_index];
        const std::uint64_t parent_mismatch = (parent_key.det[limb_index] ^ syndrome[limb_index]) & close_mask;
        if (parent_mismatch != 0) {
            no_accepted = false;
        }
        if (toggle_finite) {
            const std::uint64_t toggle_mismatch =
                parent_mismatch ^ (column.toggle_detector[limb_index] & close_mask);
            if (toggle_mismatch != 0) {
                toggle_accepted = false;
            }
        }
        if (!no_accepted && (!toggle_finite || !toggle_accepted)) {
            break;
        }
    }
    return {no_accepted, toggle_accepted};
}

double parent_mismatch_row_value(
    const State& parent,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term
) {
    const std::uint64_t bit =
        (parent.key.det[static_cast<std::size_t>(term.limb)] ^ syndrome[static_cast<std::size_t>(term.limb)])
        & term.bit;
    return bit != 0 ? 1.0 : 0.0;
}

std::size_t local_pattern_bit(
    const Key& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term,
    std::size_t index
) {
    const std::uint64_t bit =
        (key.det[static_cast<std::size_t>(term.limb)] ^ syndrome[static_cast<std::size_t>(term.limb)])
        & term.bit;
    return bit != 0 ? (static_cast<std::size_t>(1) << index) : 0U;
}

std::size_t local_pattern_index(
    const Key& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const LocalPatternTable& table
) {
    if (table.small_enabled) {
        std::size_t pattern = 0;
        switch (table.row_count) {
            case 6:
                pattern |= local_pattern_bit(key, syndrome, table.rows[5], 5);
                [[fallthrough]];
            case 5:
                pattern |= local_pattern_bit(key, syndrome, table.rows[4], 4);
                [[fallthrough]];
            case 4:
                pattern |= local_pattern_bit(key, syndrome, table.rows[3], 3);
                [[fallthrough]];
            case 3:
                pattern |= local_pattern_bit(key, syndrome, table.rows[2], 2);
                [[fallthrough]];
            case 2:
                pattern |= local_pattern_bit(key, syndrome, table.rows[1], 1);
                [[fallthrough]];
            case 1:
                pattern |= local_pattern_bit(key, syndrome, table.rows[0], 0);
                break;
            default:
                break;
        }
        return pattern;
    }
    std::size_t pattern = 0;
    for (std::size_t index = 0; index < static_cast<std::size_t>(table.row_count); ++index) {
        pattern |= local_pattern_bit(key, syndrome, table.rows[index], index);
    }
    return pattern;
}

std::pair<double, double> child_parities(
    const State& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome
) {
    double base = parent.parity_logodds;
    for (const RowTerm& term : column.before_terms) {
        if (parent_mismatch_row_value(parent, syndrome, term) != 0.0) {
            base -= term.parity;
        }
    }
    double no_parity = base;
    double toggle_parity = base;
    for (const RowTerm& term : column.after_terms) {
        if (parent_mismatch_row_value(parent, syndrome, term) != 0.0) {
            no_parity += term.parity;
        } else {
            toggle_parity += term.parity;
        }
    }
    return {no_parity, toggle_parity};
}

std::pair<double, double> child_parities_fast(
    const State& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome
) {
    if (column.pattern_table.enabled) {
        const std::size_t pattern = local_pattern_index(parent.key, syndrome, column.pattern_table);
        return {
            parent.parity_logodds + local_pattern_no_delta(column.pattern_table, pattern),
            parent.parity_logodds + local_pattern_toggle_delta(column.pattern_table, pattern),
        };
    }
    return child_parities(parent, column, syndrome);
}

void fill_no_child_key(Key& child, const Key& parent_key, const Column& column, int n_limbs, const LogicalMask& logical) {
    child = parent_key;
    child.logical = logical;
    if (column.sparse_clear_supported) {
        for (int index = 0; index < column.close_nonzero_count; ++index) {
            const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            child.det[limb_index] &= column.active_mask[limb_index];
        }
    } else {
        for (int limb = 0; limb < n_limbs; ++limb) {
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            child.det[limb_index] &= column.active_mask[limb_index];
        }
    }
}

void apply_active_toggle_to_child(Key& child, const Column& column) {
    for (int index = 0; index < column.toggle_nonzero_count; ++index) {
        const int limb = column.toggle_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        child.det[limb_index] ^= column.active_toggle_detector[limb_index];
    }
}

void fill_toggle_child_key(Key& child, const Key& parent_key, const Column& column, int n_limbs, const LogicalMask& logical) {
    fill_no_child_key(child, parent_key, column, n_limbs, logical);
    apply_active_toggle_to_child(child, column);
}

struct CandidateBetter {
    int n_limbs = 0;

    bool operator()(const Candidate& lhs, const Candidate& rhs) const {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.logmass != rhs.logmass) return lhs.logmass > rhs.logmass;
        return KeyLess{n_limbs}(lhs.key, rhs.key);
    }
};

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct Key4T {
    std::array<std::uint64_t, DetectorLimbs> det;
    std::array<std::uint64_t, LogicalLimbs> logical{};
};

using Key4 = Key4T<kMaxLogicalLimbs>;

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct State4T {
    Key4T<LogicalLimbs, DetectorLimbs> key;
    double logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
};

using State4 = State4T<kMaxLogicalLimbs>;

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct Candidate4T {
    Key4T<LogicalLimbs, DetectorLimbs> key;
    double logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
};

using Candidate4 = Candidate4T<kMaxLogicalLimbs>;

bool key4_less(const Key4& lhs, const Key4& rhs, int n_limbs) {
    if (lhs.logical != rhs.logical) return lhs.logical < rhs.logical;
    for (int index = n_limbs - 1; index >= 0; --index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        if (lhs.det[limb_index] != rhs.det[limb_index]) {
            return lhs.det[limb_index] < rhs.det[limb_index];
        }
    }
    return false;
}

bool key4_equal(const Key4& lhs, const Key4& rhs, int n_limbs) {
    if (lhs.logical != rhs.logical) return false;
    for (int index = 0; index < n_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        if (lhs.det[limb_index] != rhs.det[limb_index]) return false;
    }
    return true;
}

bool key4_equal_for_column(const Key4& lhs, const Key4& rhs, const Column& column, int n_limbs) {
    if (lhs.logical != rhs.logical) return false;
    if (column.sparse_clear_supported) {
        for (int offset = 0; offset < column.active_nonzero_count; ++offset) {
            const int index = column.active_nonzero_limbs[static_cast<std::size_t>(offset)];
            if (lhs.det[static_cast<std::size_t>(index)] != rhs.det[static_cast<std::size_t>(index)]) {
                return false;
            }
        }
        return true;
    }
    for (int index = 0; index < n_limbs; ++index) {
        const std::size_t limb_index = static_cast<std::size_t>(index);
        if (lhs.det[limb_index] != rhs.det[limb_index]) return false;
    }
    return true;
}

std::size_t hash_key4_for_column(const Key4& key, const Column& column, int n_limbs, int n_logical_limbs) {
    std::uint64_t h = static_cast<std::uint64_t>(hash_logical(key.logical, n_logical_limbs));
    if (column.sparse_clear_supported) {
        for (int offset = 0; offset < column.active_nonzero_count; ++offset) {
            const int index = column.active_nonzero_limbs[static_cast<std::size_t>(offset)];
            const std::uint64_t value = mix_hash_word(key.det[static_cast<std::size_t>(index)]);
            h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<std::size_t>(h);
    }
    for (int index = 0; index < n_limbs; ++index) {
        const std::uint64_t value = mix_hash_word(key.det[static_cast<std::size_t>(index)]);
        h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<std::size_t>(h);
}

bool det4_zero(const Key4& key, int n_limbs) {
    for (int index = 0; index < n_limbs; ++index) {
        if (key.det[static_cast<std::size_t>(index)] != 0) return false;
    }
    return true;
}

std::pair<bool, bool> closure_acceptance_sparse4(
    const Key4& parent_key,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    bool toggle_finite
) {
    bool no_accepted = true;
    bool toggle_accepted = toggle_finite;
    for (int index = 0; index < column.close_nonzero_count; ++index) {
        const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        const std::uint64_t close_mask = column.close_mask[limb_index];
        const std::uint64_t parent_mismatch = (parent_key.det[limb_index] ^ syndrome[limb_index]) & close_mask;
        if (parent_mismatch != 0) {
            no_accepted = false;
        }
        if (toggle_finite) {
            const std::uint64_t toggle_mismatch =
                parent_mismatch ^ (column.toggle_detector[limb_index] & close_mask);
            if (toggle_mismatch != 0) {
                toggle_accepted = false;
            }
        }
        if (!no_accepted && (!toggle_finite || !toggle_accepted)) {
            break;
        }
    }
    return {no_accepted, toggle_accepted};
}

double parent_mismatch_row_value4(
    const State4& parent,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term
) {
    const std::uint64_t bit =
        (parent.key.det[static_cast<std::size_t>(term.limb)] ^ syndrome[static_cast<std::size_t>(term.limb)])
        & term.bit;
    return bit != 0 ? 1.0 : 0.0;
}

std::size_t local_pattern_bit4(
    const Key4& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term,
    std::size_t index
) {
    const std::uint64_t bit =
        (key.det[static_cast<std::size_t>(term.limb)] ^ syndrome[static_cast<std::size_t>(term.limb)])
        & term.bit;
    return bit != 0 ? (static_cast<std::size_t>(1) << index) : 0U;
}

std::size_t local_pattern_index4(
    const Key4& key,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const LocalPatternTable& table
) {
    if (table.small_enabled) {
        std::size_t pattern = 0;
        switch (table.row_count) {
            case 6:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[5], 5);
                [[fallthrough]];
            case 5:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[4], 4);
                [[fallthrough]];
            case 4:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[3], 3);
                [[fallthrough]];
            case 3:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[2], 2);
                [[fallthrough]];
            case 2:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[1], 1);
                [[fallthrough]];
            case 1:
                pattern |= local_pattern_bit4(key, syndrome, table.rows[0], 0);
                break;
            default:
                break;
        }
        return pattern;
    }
    std::size_t pattern = 0;
    for (std::size_t index = 0; index < static_cast<std::size_t>(table.row_count); ++index) {
        pattern |= local_pattern_bit4(key, syndrome, table.rows[index], index);
    }
    return pattern;
}

std::pair<double, double> child_parities4(
    const State4& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome
) {
    double base = parent.parity_logodds;
    for (const RowTerm& term : column.before_terms) {
        if (parent_mismatch_row_value4(parent, syndrome, term) != 0.0) {
            base -= term.parity;
        }
    }
    double no_parity = base;
    double toggle_parity = base;
    for (const RowTerm& term : column.after_terms) {
        if (parent_mismatch_row_value4(parent, syndrome, term) != 0.0) {
            no_parity += term.parity;
        } else {
            toggle_parity += term.parity;
        }
    }
    return {no_parity, toggle_parity};
}

std::pair<double, double> child_parities_fast4(
    const State4& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome
) {
    if (column.pattern_table.enabled) {
        const std::size_t pattern = local_pattern_index4(parent.key, syndrome, column.pattern_table);
        return {
            parent.parity_logodds + local_pattern_no_delta(column.pattern_table, pattern),
            parent.parity_logodds + local_pattern_toggle_delta(column.pattern_table, pattern),
        };
    }
    return child_parities4(parent, column, syndrome);
}

void fill_no_child_key4(Key4& child, const Key4& parent_key, const Column& column, int n_limbs, const LogicalMask& logical) {
    child = parent_key;
    child.logical = logical;
    if (column.sparse_clear_supported) {
        for (int index = 0; index < column.close_nonzero_count; ++index) {
            const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            child.det[limb_index] &= column.active_mask[limb_index];
        }
    } else {
        for (int limb = 0; limb < n_limbs; ++limb) {
            const std::size_t limb_index = static_cast<std::size_t>(limb);
            child.det[limb_index] &= column.active_mask[limb_index];
        }
    }
}

void apply_active_toggle_to_child4(Key4& child, const Column& column) {
    for (int index = 0; index < column.toggle_nonzero_count; ++index) {
        const int limb = column.toggle_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        child.det[limb_index] ^= column.active_toggle_detector[limb_index];
    }
}

void fill_toggle_child_key4(Key4& child, const Key4& parent_key, const Column& column, int n_limbs, const LogicalMask& logical) {
    fill_no_child_key4(child, parent_key, column, n_limbs, logical);
    apply_active_toggle_to_child4(child, column);
}

bool use_compact_logical_float_key(const NativeModel& model) {
    return model.n_logical_limbs <= 1
        && !model.force_full_key
        && !model.has_completion_constraints
        && model.n_limbs > kCompactLimbs
        && model.active4_supported
        && !compact_logical_disabled();
}

bool completion_constraint_accepts4(
    const Key4& key,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int n_limbs
) {
    if (!column.completion_constraint_enabled) return true;
    unsigned parity = 0;
    for (int limb = 0; limb < n_limbs; ++limb) {
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        parity ^= static_cast<unsigned>(__builtin_parityll(
            key.det[limb_index] & column.completion_constraint_active_mask[limb_index]
        ));
        parity ^= static_cast<unsigned>(__builtin_parityll(
            syndrome[limb_index] & column.completion_constraint_syndrome_mask[limb_index]
        ));
    }
    return parity == 0;
}

bool completion_constraint_accepts(
    const Key& key,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int n_limbs
) {
    if (!column.completion_constraint_enabled) return true;
    unsigned parity = 0;
    for (int limb = 0; limb < n_limbs; ++limb) {
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        parity ^= static_cast<unsigned>(__builtin_parityll(
            key.det[limb_index] & column.completion_constraint_active_mask[limb_index]
        ));
        parity ^= static_cast<unsigned>(__builtin_parityll(
            syndrome[limb_index] & column.completion_constraint_syndrome_mask[limb_index]
        ));
    }
    return parity == 0;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
std::uint64_t active4_parent_term_limb(const State4T<LogicalLimbs, DetectorLimbs>& parent, const RowTerm& term) {
    if (term.active4_slot < 0) return 0;
    return parent.key.det[static_cast<std::size_t>(term.active4_slot)];
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs, bool IncludeSyndrome = true>
std::size_t local_pattern_bit_active4(
    const State4T<LogicalLimbs, DetectorLimbs>& parent,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const RowTerm& term,
    std::size_t index
) {
    std::uint64_t value = active4_parent_term_limb(parent, term);
    if constexpr (IncludeSyndrome) {
        value ^= syndrome[static_cast<std::size_t>(term.limb)];
    }
    const std::uint64_t bit = value & term.bit;
    return bit != 0 ? (static_cast<std::size_t>(1) << index) : 0U;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs, bool IncludeSyndrome = true>
std::size_t local_pattern_index_active4(
    const State4T<LogicalLimbs, DetectorLimbs>& parent,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    const LocalPatternTable& table
) {
    if (table.small_enabled) {
        std::size_t pattern = 0;
        switch (table.row_count) {
            case 6:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[5], 5);
                [[fallthrough]];
            case 5:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[4], 4);
                [[fallthrough]];
            case 4:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[3], 3);
                [[fallthrough]];
            case 3:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[2], 2);
                [[fallthrough]];
            case 2:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[1], 1);
                [[fallthrough]];
            case 1:
                pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[0], 0);
                break;
            default:
                break;
        }
        return pattern;
    }
    std::size_t pattern = 0;
    for (std::size_t index = 0; index < static_cast<std::size_t>(table.row_count); ++index) {
        pattern |= local_pattern_bit_active4<LogicalLimbs, DetectorLimbs, IncludeSyndrome>(parent, syndrome, table.rows[index], index);
    }
    return pattern;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
bool active4_key_less_after(
    const Key4T<LogicalLimbs, DetectorLimbs>& lhs,
    const Key4T<LogicalLimbs, DetectorLimbs>& rhs,
    const Column& column,
    int n_logical_limbs
) {
    if (!logical_equal_limited(lhs.logical, rhs.logical, n_logical_limbs)) {
        return logical_less_limited(lhs.logical, rhs.logical, n_logical_limbs);
    }
    for (int slot = column.active_nonzero_count - 1; slot >= 0; --slot) {
        const std::size_t slot_index = static_cast<std::size_t>(slot);
        if (lhs.det[slot_index] != rhs.det[slot_index]) {
            return lhs.det[slot_index] < rhs.det[slot_index];
        }
    }
    return false;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
bool active4_key_equal_after(
    const Key4T<LogicalLimbs, DetectorLimbs>& lhs,
    const Key4T<LogicalLimbs, DetectorLimbs>& rhs,
    const Column& column,
    int n_logical_limbs
) {
    if (!logical_equal_limited(lhs.logical, rhs.logical, n_logical_limbs)) return false;
    for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
        const std::size_t slot_index = static_cast<std::size_t>(slot);
        if (lhs.det[slot_index] != rhs.det[slot_index]) return false;
    }
    return true;
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
std::size_t active4_hash_after(const Key4T<LogicalLimbs, DetectorLimbs>& key, const Column& column, int n_logical_limbs) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && !defined(FRONTIERFAST_DISABLE_CRC_HASH)
    if constexpr (LogicalLimbs == 1 && DetectorLimbs == 4) {
        // Bucket placement only: full keys still determine equality, and
        // candidate insertion/accumulation order remains unchanged.
        std::uint32_t h = __crc32cd(0, key.logical[0]);
        for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
            h = __crc32cd(h, key.det[static_cast<std::size_t>(slot)]);
        }
        return static_cast<std::size_t>(h);
    }
#endif
    std::uint64_t h = static_cast<std::uint64_t>(hash_logical(key.logical, n_logical_limbs));
    for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
        const std::uint64_t value = mix_hash_word(key.det[static_cast<std::size_t>(slot)]);
        h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<std::size_t>(h);
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
std::pair<bool, bool> closure_acceptance_active4(
    const State4T<LogicalLimbs, DetectorLimbs>& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    bool toggle_finite
) {
    bool no_accepted = true;
    bool toggle_accepted = toggle_finite;
    for (int index = 0; index < column.close_nonzero_count; ++index) {
        const int limb = column.close_nonzero_limbs[static_cast<std::size_t>(index)];
        const std::size_t limb_index = static_cast<std::size_t>(limb);
        const std::uint64_t close_mask = column.close_mask[limb_index];
        const std::uint64_t parent_mismatch =
            ((column.before_slot_by_limb4[limb_index] < 0
                  ? 0
                  : parent.key.det[static_cast<std::size_t>(column.before_slot_by_limb4[limb_index])])
             ^ syndrome[limb_index]) & close_mask;
        if (parent_mismatch != 0) {
            no_accepted = false;
        }
        if (toggle_finite) {
            const std::uint64_t toggle_mismatch =
                parent_mismatch ^ (column.toggle_detector[limb_index] & close_mask);
            if (toggle_mismatch != 0) {
                toggle_accepted = false;
            }
        }
        if (!no_accepted && (!toggle_finite || !toggle_accepted)) {
            break;
        }
    }
    return {no_accepted, toggle_accepted};
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
std::pair<double, double> child_parities_active4(
    const State4T<LogicalLimbs, DetectorLimbs>& parent,
    const Column& column,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    std::size_t prepared_syndrome_pattern = std::numeric_limits<std::size_t>::max()
) {
    if (column.pattern_table.enabled) {
        const std::size_t pattern = prepared_syndrome_pattern == std::numeric_limits<std::size_t>::max()
            ? local_pattern_index_active4(parent, syndrome, column.pattern_table)
            : (local_pattern_index_active4<LogicalLimbs, DetectorLimbs, false>(parent, syndrome, column.pattern_table) ^ prepared_syndrome_pattern);
        return {
            parent.parity_logodds + local_pattern_no_delta(column.pattern_table, pattern),
            parent.parity_logodds + local_pattern_toggle_delta(column.pattern_table, pattern),
        };
    }

    double base = parent.parity_logodds;
    for (const RowTerm& term : column.before_terms) {
        const std::uint64_t bit =
            (active4_parent_term_limb(parent, term) ^ syndrome[static_cast<std::size_t>(term.limb)])
            & term.bit;
        if (bit != 0) base -= term.parity;
    }
    double no_parity = base;
    double toggle_parity = base;
    for (const RowTerm& term : column.after_terms) {
        const std::uint64_t bit =
            (active4_parent_term_limb(parent, term) ^ syndrome[static_cast<std::size_t>(term.limb)])
            & term.bit;
        if (bit != 0) {
            no_parity += term.parity;
        } else {
            toggle_parity += term.parity;
        }
    }
    return {no_parity, toggle_parity};
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
void fill_no_child_key_active4(
    Key4T<LogicalLimbs, DetectorLimbs>& child,
    const State4T<LogicalLimbs, DetectorLimbs>& parent,
    const Column& column,
    const std::array<std::uint64_t, LogicalLimbs>& logical
) {
    if (column.active4_no_child_identity) {
        child = parent.key;
        child.logical = logical;
        return;
    }
    child.logical = logical;
    for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
        const int before_slot = column.active_before_slots4[static_cast<std::size_t>(slot)];
        std::uint64_t value = 0;
        if (before_slot >= 0) {
            value = parent.key.det[static_cast<std::size_t>(before_slot)]
                & column.active_slot_masks4[static_cast<std::size_t>(slot)];
        }
        child.det[static_cast<std::size_t>(slot)] = value;
    }
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
void apply_active_toggle_to_child_active4(Key4T<LogicalLimbs, DetectorLimbs>& child, const Column& column) {
    for (int slot = 0; slot < column.active_nonzero_count; ++slot) {
        child.det[static_cast<std::size_t>(slot)] ^= column.active_toggle_slots4[static_cast<std::size_t>(slot)];
    }
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct Active4CandidateBetterT {
    const Column* column = nullptr;
    int n_logical_limbs = kMaxLogicalLimbs;

    bool operator()(const Candidate4T<LogicalLimbs, DetectorLimbs>& lhs, const Candidate4T<LogicalLimbs, DetectorLimbs>& rhs) const {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.logmass != rhs.logmass) return lhs.logmass > rhs.logmass;
        return active4_key_less_after(lhs.key, rhs.key, *column, n_logical_limbs);
    }
};

using Active4CandidateBetter = Active4CandidateBetterT<kMaxLogicalLimbs>;

void validate_decode_parameters(int K, double Delta, double score_alpha);

void validate_decode_parameters(int K, double Delta, double score_alpha) {
    if (K <= 0) {
        throw std::runtime_error("K must be positive");
    }
    if (Delta < 0.0) {
        throw std::runtime_error("Delta must be non-negative");
    }
    if (!std::isfinite(score_alpha) || score_alpha < 0.0) {
        throw std::runtime_error("score_alpha must be finite and non-negative");
    }
}

} // namespace
