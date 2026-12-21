// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Isolated private extension for Dual-Weight (Q-Pruned, P-Scored) Guided Frontier:
// Tracks both exact physical prefix log-mass (phys_logmass) and guided prefix log-mass
// (guide_logmass) per Markovian state (active_detector_mask, logical_mask), while using
// sparse O(|changed|) suffix-parity and prefix-logodds updates with exact 0-ULP restoration.
// Leaves _frontier_fast_native.cpp and _nonsuppressive_guided_native.cpp completely untouched.
#define PyInit__frontier_fast_native PyInit__dual_weight_guided_native_base
#include "_frontier_fast_native.cpp"
#undef PyInit__frontier_fast_native

#include <cstring>

namespace {

template <bool MaxGuideMerge>
inline double combine_guide_logmass(double a, double b) noexcept {
    if constexpr (MaxGuideMerge) {
        if (!std::isfinite(a)) return b;
        if (!std::isfinite(b)) return a;
        return std::max(a, b);
    } else {
        return logaddexp_pair(a, b);
    }
}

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

// ============================================================================
// Dual-Weight State, Candidate, and Workspace Types
// ============================================================================

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct DualState4T : State4T<LogicalLimbs, DetectorLimbs> {
    double guide_logmass = -std::numeric_limits<double>::infinity();
};

using DualState4 = DualState4T<kMaxLogicalLimbs>;

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct DualCandidate4T {
    Key4T<LogicalLimbs, DetectorLimbs> key;
    double phys_logmass = -std::numeric_limits<double>::infinity();
    double guide_logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
};

using DualCandidate4 = DualCandidate4T<kMaxLogicalLimbs>;

struct DualLazyCandidate {
    std::uint32_t parent_index;
    bool toggle;
    double phys_logmass;
    double guide_logmass;
    double parity_logodds;
    double score;
};

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct DualCompact4WorkspaceT {
    std::vector<DualState4T<LogicalLimbs, DetectorLimbs>> states;
    std::vector<DualCandidate4T<LogicalLimbs, DetectorLimbs>> merged;
    std::vector<std::size_t> survivor_indices;
    std::vector<std::size_t> secondary_indices;
    std::vector<std::uint8_t> kept_flags;
    std::vector<std::size_t> merge_bucket_indices;
    std::vector<std::uint32_t> merge_bucket_generations;
    std::uint32_t merge_generation = 1;
    std::vector<DualLazyCandidate> lazy_merged;
    std::vector<DualState4T<LogicalLimbs, DetectorLimbs>> lazy_next_states;
    std::vector<std::uint64_t> lazy_buckets;
    std::vector<std::size_t> pair_hashes;
    std::vector<std::uint8_t> pair_seen;
    std::uint32_t lazy_generation = 1;
};

struct DualCompact4Workspace : DualCompact4WorkspaceT<kMaxLogicalLimbs> {
    DualCompact4WorkspaceT<1> compact_logical;
    DualCompact4WorkspaceT<1, 4> compact_detector4;
};

struct DualState : State {
    double guide_logmass = -std::numeric_limits<double>::infinity();
};

struct DualCandidate {
    Key key;
    double phys_logmass = -std::numeric_limits<double>::infinity();
    double guide_logmass = -std::numeric_limits<double>::infinity();
    double parity_logodds = 0.0;
    double score = -std::numeric_limits<double>::infinity();
};

struct DualFullWorkspace {
    std::vector<DualState> states;
    std::vector<DualCandidate> merged;
    std::vector<DualCandidate> toggle_candidates;
    std::vector<std::size_t> survivor_indices;
    std::vector<std::size_t> secondary_indices;
    std::vector<std::uint8_t> kept_flags;
    std::vector<std::size_t> merge_bucket_indices;
    std::vector<std::uint32_t> merge_bucket_generations;
    std::uint32_t merge_generation = 1;
};

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs>
struct DualActive4CandidateBetterT {
    const Column* column = nullptr;
    int n_logical_limbs = kMaxLogicalLimbs;

    bool operator()(
        const DualCandidate4T<LogicalLimbs, DetectorLimbs>& lhs,
        const DualCandidate4T<LogicalLimbs, DetectorLimbs>& rhs
    ) const {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.guide_logmass != rhs.guide_logmass) return lhs.guide_logmass > rhs.guide_logmass;
        if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
        return active4_key_less_after(lhs.key, rhs.key, *column, n_logical_limbs);
    }
};

struct DualCompact4CandidateBetter {
    int n_limbs = 0;

    bool operator()(const DualCandidate4& lhs, const DualCandidate4& rhs) const {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.guide_logmass != rhs.guide_logmass) return lhs.guide_logmass > rhs.guide_logmass;
        if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
        return key4_less(lhs.key, rhs.key, n_limbs);
    }
};

struct DualFullCandidateBetter {
    int n_limbs = 0;

    bool operator()(const DualCandidate& lhs, const DualCandidate& rhs) const {
        if (lhs.score != rhs.score) return lhs.score > rhs.score;
        if (lhs.guide_logmass != rhs.guide_logmass) return lhs.guide_logmass > rhs.guide_logmass;
        if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
        return KeyLess{n_limbs}(lhs.key, rhs.key);
    }
};

// Shared pruning helper for DualCandidate4T / DualCandidate / DualLazyCandidate
template <typename CandVec, typename BetterIndexFn>
void prune_dual_candidates_generic(
    CandVec& merged,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    bool disable_one_pass_prune,
    std::size_t one_pass_prune_min,
    bool disable_final_prune_sort,
    bool profile_enabled,
    std::vector<std::size_t>& survivor_indices,
    std::vector<std::size_t>& secondary_indices,
    std::vector<std::uint8_t>& kept_flags,
    DecodeStats& stats,
    BetterIndexFn&& better_index
) {
    survivor_indices.clear();
    if (score_mode == 0) {
        double best_score = -std::numeric_limits<double>::infinity();
        const bool use_one_pass_prune =
            !disable_one_pass_prune && merged.size() >= one_pass_prune_min;
        if (!use_one_pass_prune) {
            for (auto& candidate : merged) {
                candidate.score = candidate.guide_logmass + score_alpha * candidate.parity_logodds;
                if (profile_enabled) stats.profile_score_evals += 1ULL;
                if (candidate.score > best_score) best_score = candidate.score;
            }
            const double cutoff = best_score - Delta;
            survivor_indices.reserve(merged.size());
            for (std::size_t index = 0; index < merged.size(); ++index) {
                if (merged[index].score >= cutoff) survivor_indices.push_back(index);
            }
        } else {
            survivor_indices.reserve(merged.size());
            for (std::size_t index = 0; index < merged.size(); ++index) {
                auto& candidate = merged[index];
                candidate.score = candidate.guide_logmass + score_alpha * candidate.parity_logodds;
                if (profile_enabled) stats.profile_score_evals += 1ULL;
                if (candidate.score > best_score) best_score = candidate.score;
                if (candidate.score >= best_score - Delta) {
                    survivor_indices.push_back(index);
                }
            }
            const double cutoff = best_score - Delta;
            std::size_t write_index = 0;
            for (std::size_t read_index = 0; read_index < survivor_indices.size(); ++read_index) {
                const std::size_t candidate_index = survivor_indices[read_index];
                if (merged[candidate_index].score >= cutoff) {
                    survivor_indices[write_index] = candidate_index;
                    write_index += 1U;
                }
            }
            survivor_indices.resize(write_index);
        }
        if (static_cast<int>(survivor_indices.size()) > K) {
            if (profile_enabled) stats.profile_nth_element_calls += 1ULL;
            std::nth_element(
                survivor_indices.begin(),
                survivor_indices.begin() + K,
                survivor_indices.end(),
                better_index
            );
            survivor_indices.resize(static_cast<std::size_t>(K));
        }
        if (!disable_final_prune_sort) {
            std::sort(survivor_indices.begin(), survivor_indices.end(), better_index);
        }
        return;
    }

    // score_mode == 1 (max_margin_envelope) or score_mode == 2 (quota_reserve 75/25)
    double best_guide = -std::numeric_limits<double>::infinity();
    double best_phys = -std::numeric_limits<double>::infinity();
    for (auto& candidate : merged) {
        const double fut = score_alpha * candidate.parity_logodds;
        const double sg = candidate.guide_logmass + fut;
        const double sp = candidate.phys_logmass + fut;
        candidate.score = sg; // temporarily cache sg
        if (sg > best_guide) best_guide = sg;
        if (sp > best_phys) best_phys = sp;
    }
    if (profile_enabled) stats.profile_score_evals += static_cast<std::uint64_t>(merged.size());

    if (score_mode == 1) {
        survivor_indices.reserve(merged.size());
        for (std::size_t index = 0; index < merged.size(); ++index) {
            auto& candidate = merged[index];
            const double sg_rel = candidate.score - best_guide;
            const double sp_rel = (candidate.phys_logmass + score_alpha * candidate.parity_logodds) - best_phys;
            candidate.score = std::max(sg_rel, sp_rel);
            if (candidate.score >= -Delta) {
                survivor_indices.push_back(index);
            }
        }
        if (static_cast<int>(survivor_indices.size()) > K) {
            if (profile_enabled) stats.profile_nth_element_calls += 1ULL;
            std::nth_element(
                survivor_indices.begin(),
                survivor_indices.begin() + K,
                survivor_indices.end(),
                better_index
            );
            survivor_indices.resize(static_cast<std::size_t>(K));
        }
        if (!disable_final_prune_sort) {
            std::sort(survivor_indices.begin(), survivor_indices.end(), better_index);
        }
        return;
    }

    // score_mode == 2: dual quota reserve (75% guided, 25% physical, union <= K)
    secondary_indices.clear();
    survivor_indices.reserve(merged.size());
    secondary_indices.reserve(merged.size());
    for (std::size_t index = 0; index < merged.size(); ++index) {
        auto& candidate = merged[index];
        const double sg_rel = candidate.score - best_guide;
        const double sp_rel = (candidate.phys_logmass + score_alpha * candidate.parity_logodds) - best_phys;
        if (sg_rel >= -Delta) survivor_indices.push_back(index);
        if (sp_rel >= -Delta) secondary_indices.push_back(index);
        candidate.score = std::max(sg_rel, sp_rel);
    }
    if (survivor_indices.size() + secondary_indices.size() <= static_cast<std::size_t>(K)) {
        kept_flags.assign(merged.size(), 0);
        for (std::size_t idx : survivor_indices) kept_flags[idx] = 1;
        for (std::size_t idx : secondary_indices) {
            if (!kept_flags[idx]) {
                kept_flags[idx] = 1;
                survivor_indices.push_back(idx);
            }
        }
        if (!disable_final_prune_sort) {
            std::sort(survivor_indices.begin(), survivor_indices.end(), better_index);
        }
        return;
    }
    const std::size_t k_total = static_cast<std::size_t>(K);
    const std::size_t k_guide = (3U * k_total + 3U) / 4U;
    auto better_guide = [&](std::size_t a, std::size_t b) {
        const double sga = (merged[a].guide_logmass + score_alpha * merged[a].parity_logodds) - best_guide;
        const double sgb = (merged[b].guide_logmass + score_alpha * merged[b].parity_logodds) - best_guide;
        if (sga != sgb) return sga > sgb;
        return better_index(a, b);
    };
    auto better_phys = [&](std::size_t a, std::size_t b) {
        const double spa = (merged[a].phys_logmass + score_alpha * merged[a].parity_logodds) - best_phys;
        const double spb = (merged[b].phys_logmass + score_alpha * merged[b].parity_logodds) - best_phys;
        if (spa != spb) return spa > spb;
        return better_index(a, b);
    };
    if (survivor_indices.size() > k_guide) {
        std::nth_element(survivor_indices.begin(), survivor_indices.begin() + k_guide, survivor_indices.end(), better_guide);
        survivor_indices.resize(k_guide);
    }
    kept_flags.assign(merged.size(), 0);
    for (std::size_t idx : survivor_indices) kept_flags[idx] = 1;
    if (survivor_indices.size() < k_total && !secondary_indices.empty()) {
        std::size_t write = 0;
        for (std::size_t idx : secondary_indices) {
            if (!kept_flags[idx]) secondary_indices[write++] = idx;
        }
        secondary_indices.resize(write);
        const std::size_t rem = k_total - survivor_indices.size();
        if (secondary_indices.size() > rem) {
            std::nth_element(secondary_indices.begin(), secondary_indices.begin() + rem, secondary_indices.end(), better_phys);
            secondary_indices.resize(rem);
        }
        for (std::size_t idx : secondary_indices) {
            survivor_indices.push_back(idx);
        }
    }
    if (!disable_final_prune_sort) {
        std::sort(survivor_indices.begin(), survivor_indices.end(), better_index);
    }
}

// ============================================================================
// Dual-Weight Active4 Lazy Pair Step & Full Active4 Traversal
// ============================================================================

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs, bool MaxGuideMerge>
bool dual_active_pair_step(
    const NativeModel& model,
    const Column& column,
    double g_no_const,
    double g_tog_lo,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    bool disable_one_pass_prune,
    std::size_t one_pass_prune_min,
    bool disable_final_prune_sort,
    bool profile_enabled,
    std::size_t prepared_syndrome_pattern,
    DualCompact4WorkspaceT<LogicalLimbs, DetectorLimbs>& workspace,
    DecodeResult& result
) {
    (void)disable_one_pass_prune;
    using Key4 = Key4T<LogicalLimbs, DetectorLimbs>;
    using DualState4Local = DualState4T<LogicalLimbs, DetectorLimbs>;
    auto& states = workspace.states;
    auto& merged = workspace.lazy_merged;
    auto& next_states = workspace.lazy_next_states;
    auto& buckets = workspace.lazy_buckets;
    auto& generation = workspace.lazy_generation;
    auto& hashes = workspace.pair_hashes;
    auto& paired = workspace.pair_seen;
    auto& indices = workspace.survivor_indices;
    const std::size_t n = states.size();
    merged.clear();
    merged.reserve(2 * n);
    hashes.resize(n);
    paired.assign(n, 0);
    const std::size_t bucket_count = merge_bucket_count_for(n + 2);
    const std::size_t bucket_mask = bucket_count - 1;
    if (buckets.size() < bucket_count) buckets.resize(bucket_count, 0);
    if (++generation >= 65536U) {
        std::fill(buckets.begin(), buckets.end(), 0);
        generation = 1;
    }
    const double transition_started = model.collect_phase_timing ? now_seconds() : 0.;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t hash = active4_hash_after(states[i].key, column, model.n_logical_limbs);
        hashes[i] = hash;
        std::size_t slot = hash & bucket_mask;
        while ((buckets[slot] >> 48) == generation) slot = (slot + 1) & bucket_mask;
        if (profile_enabled) {
            const std::uint64_t probes = ((slot - (hash & bucket_mask)) & bucket_mask) + 1;
            result.stats.profile_hash_probe_total += probes;
            result.stats.profile_hash_probe_max = std::max(result.stats.profile_hash_probe_max, probes);
        }
        buckets[slot] = (static_cast<std::uint64_t>(generation) << 48)
            | ((static_cast<std::uint64_t>(hash) & 0xffff0000ULL) << 16)
            | static_cast<std::uint32_t>(i);
    }
    Key4 delta{};
    std::copy_n(column.toggle_logical.begin(), LogicalLimbs, delta.logical.begin());
    for (int slot = 0; slot < column.active_nonzero_count; ++slot)
        delta.det[slot] = column.active_toggle_slots4[slot];
    const std::size_t hash_delta = active4_hash_after(delta, column, model.n_logical_limbs);
    auto toggle_key = [&](const Key4& input) {
        Key4 key = input;
        logical_xor_inplace(key.logical, column.toggle_logical, model.n_logical_limbs);
        apply_active_toggle_to_child_active4(key, column);
        return key;
    };
    const double p_no_const = column.no_error_log_const;
    const double p_tog_lo = column.toggle_logodds;
    for (std::size_t i = 0; i < n; ++i) {
        if (paired[i]) continue;
        const DualState4Local& parent = states[i];
        std::size_t hash;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && !defined(FRONTIERFAST_DISABLE_CRC_HASH)
        if constexpr (LogicalLimbs == 1 && DetectorLimbs == 4) hash = hashes[i] ^ hash_delta;
        else
#endif
            hash = active4_hash_after(toggle_key(parent.key), column, model.n_logical_limbs);
        const std::uint64_t fingerprint = (static_cast<std::uint64_t>(hash) & 0xffff0000ULL) << 16;
        std::size_t slot = hash & bucket_mask;
        std::size_t partner = n;
        while ((buckets[slot] >> 48) == generation) {
            if ((buckets[slot] & 0x0000ffff00000000ULL) == fingerprint) {
                const std::size_t j = static_cast<std::uint32_t>(buckets[slot]);
                if (active4_key_equal_after(states[j].key, toggle_key(parent.key), column, model.n_logical_limbs)) {
                    partner = j;
                    break;
                }
            }
            slot = (slot + 1) & bucket_mask;
        }
        if (profile_enabled) {
            const std::uint64_t probes = ((slot - (hash & bucket_mask)) & bucket_mask) + 1;
            result.stats.profile_hash_probe_total += probes;
            result.stats.profile_hash_probe_max = std::max(result.stats.profile_hash_probe_max, probes);
        }
        const auto parity = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
        const double p_base = parent.logmass + p_no_const;
        double no_phys = p_base;
        double toggle_phys = p_base + p_tog_lo;

        const double g_base = parent.guide_logmass + g_no_const;
        double no_guide = g_base;
        double toggle_guide = g_base + g_tog_lo;

        if (partner == i) {
            no_phys = logaddexp_pair(no_phys, toggle_phys);
            no_guide = combine_guide_logmass<MaxGuideMerge>(no_guide, toggle_guide);
            merged.push_back(DualLazyCandidate{static_cast<std::uint32_t>(i), false, no_phys, no_guide, parity.first, 0.});
            if (profile_enabled) ++result.stats.profile_merge_duplicate_count;
        } else {
            if (partner < n) {
                paired[partner] = 1;
                const double partner_p_base = states[partner].logmass + p_no_const;
                no_phys = logaddexp_pair(no_phys, partner_p_base + p_tog_lo);
                toggle_phys = logaddexp_pair(toggle_phys, partner_p_base);

                const double partner_g_base = states[partner].guide_logmass + g_no_const;
                no_guide = combine_guide_logmass<MaxGuideMerge>(no_guide, partner_g_base + g_tog_lo);
                toggle_guide = combine_guide_logmass<MaxGuideMerge>(toggle_guide, partner_g_base);
                if (profile_enabled) result.stats.profile_merge_duplicate_count += 2;
            }
            merged.push_back(DualLazyCandidate{static_cast<std::uint32_t>(i), false, no_phys, no_guide, parity.first, 0.});
            merged.push_back(DualLazyCandidate{static_cast<std::uint32_t>(i), true, toggle_phys, toggle_guide, parity.second, 0.});
        }
    }
    result.stats.transition_evals += 2 * n;
    if (profile_enabled) {
        ++result.stats.profile_generic_merge_columns;
        result.stats.profile_emit_child_calls += 2 * n;
    }
    if (model.collect_phase_timing) result.stats.transition_time_s += now_seconds() - transition_started;
    const std::uint64_t candidate_count = merged.size();
    result.stats.max_pre_prune_state_count = std::max(result.stats.max_pre_prune_state_count, candidate_count);
    result.stats.sum_pre_prune_state_count += candidate_count;
    const double prune_started = model.collect_phase_timing ? now_seconds() : 0.;

    auto materialize = [&](const DualLazyCandidate& candidate) {
        Key4 key = states[candidate.parent_index].key;
        const std::uint64_t mask = 0ULL - static_cast<std::uint64_t>(candidate.toggle);
        for (int limb = 0; limb < model.n_logical_limbs; ++limb)
            key.logical[limb] ^= column.toggle_logical[limb] & mask;
        for (int slot = 0; slot < column.active_nonzero_count; ++slot)
            key.det[slot] ^= column.active_toggle_slots4[slot] & mask;
        return key;
    };

    if (score_mode == 0 && disable_final_prune_sort && merged.size() <= static_cast<std::size_t>(K)) {
        double best = -std::numeric_limits<double>::infinity();
        for (auto& candidate : merged) {
            candidate.score = candidate.guide_logmass + score_alpha * candidate.parity_logodds;
            if (candidate.score > best) best = candidate.score;
        }
        if (profile_enabled) result.stats.profile_score_evals += candidate_count;
        const double cutoff = best - Delta;
        next_states.clear();
        next_states.reserve(merged.size());
        for (const auto& candidate : merged) {
            if (candidate.score >= cutoff) {
                next_states.push_back(DualState4Local{
                    State4T<LogicalLimbs, DetectorLimbs>{materialize(candidate), candidate.phys_logmass, candidate.parity_logodds},
                    candidate.guide_logmass
                });
            }
        }
    } else {
        auto better_index = [&](std::size_t a, std::size_t b) {
            const auto& lhs = merged[a];
            const auto& rhs = merged[b];
            if (lhs.score != rhs.score) return lhs.score > rhs.score;
            if (lhs.guide_logmass != rhs.guide_logmass) return lhs.guide_logmass > rhs.guide_logmass;
            if (lhs.phys_logmass != rhs.phys_logmass) return lhs.phys_logmass > rhs.phys_logmass;
            return active4_key_less_after(materialize(lhs), materialize(rhs), column, model.n_logical_limbs);
        };
        prune_dual_candidates_generic(
            merged, K, Delta, score_alpha, score_mode,
            true /* lazy pair uses exact two-pass just like active_pair_step */,
            one_pass_prune_min, disable_final_prune_sort, profile_enabled,
            indices, workspace.secondary_indices, workspace.kept_flags,
            result.stats, better_index
        );
        next_states.clear();
        next_states.reserve(indices.size());
        for (auto index : indices) {
            const auto& candidate = merged[index];
            next_states.push_back(DualState4Local{
                State4T<LogicalLimbs, DetectorLimbs>{materialize(candidate), candidate.phys_logmass, candidate.parity_logodds},
                candidate.guide_logmass
            });
        }
    }
    states.swap(next_states);
    record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(states.size()));
    if (model.collect_phase_timing) result.stats.prune_time_s += now_seconds() - prune_started;
    return !states.empty();
}

template <std::size_t LogicalLimbs, std::size_t DetectorLimbs = kCompactLimbs, bool MaxGuideMerge = false>
DecodeResult decode_dual_active4_with_workspace_impl(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    DualCompact4WorkspaceT<LogicalLimbs, DetectorLimbs>& workspace
) {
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

    states.clear();
    states.push_back(DualState4Local{BaseState4{Key4{}, 0.0, 0.0}, 0.0});

    for (std::size_t column_index = 0; column_index < model.columns.size(); ++column_index) {
        const Column& column = model.columns[column_index];
        const double p_no_const = column.no_error_log_const;
        const double p_tog_lo = column.toggle_logodds;
        const double g_no_const = guide_no_error_log_const[column_index];
        const double g_tog_lo = guide_toggle_logodds[column_index];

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
                    std::uint64_t probes = 1ULL;
                    while (merge_bucket_generations[slot] == merge_generation) {
                        slot = (slot + 1U) & merge_bucket_mask;
                        probes += 1ULL;
                    }
                    if (profile_enabled) {
                        result.stats.profile_hash_probe_total += probes;
                        result.stats.profile_hash_probe_max =
                            std::max(result.stats.profile_hash_probe_max, probes);
                    }
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                }
                use_merge_index = true;
            }
            std::size_t slot = active4_hash_after(key, column, model.n_logical_limbs) & merge_bucket_mask;
            std::uint64_t probes = 1ULL;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    if (profile_enabled) {
                        result.stats.profile_hash_probe_total += probes;
                        result.stats.profile_hash_probe_max =
                            std::max(result.stats.profile_hash_probe_max, probes);
                    }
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
                    if (profile_enabled) {
                        result.stats.profile_merge_duplicate_count += 1ULL;
                        result.stats.profile_hash_probe_total += probes;
                        result.stats.profile_hash_probe_max =
                            std::max(result.stats.profile_hash_probe_max, probes);
                    }
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
                probes += 1ULL;
            }
        };

        const double transition_started = model.collect_phase_timing ? now_seconds() : 0.0;
        const bool toggle_finite = std::isfinite(p_tog_lo);
        const bool close_empty = column.close_nonzero_count == 0;
        result.stats.transition_evals +=
            static_cast<std::uint64_t>(states.size()) * static_cast<std::uint64_t>(toggle_finite ? 2 : 1);

        if (use_single_parent_step && states.size() == 1 && score_mode == 0) {
            const DualState4Local parent = states[0];
            const auto closure_acceptance =
                closure_acceptance_active4(parent, column, syndrome, toggle_finite);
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
                const auto parity_pair = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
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
            const double prune_started = model.collect_phase_timing ? now_seconds() : 0.0;
            first_candidate.score = first_candidate.guide_logmass + score_alpha * first_candidate.parity_logodds;
            if (profile_enabled) result.stats.profile_score_evals += 1ULL;
            double best_score = first_candidate.score;
            if (have_second_candidate) {
                second_candidate.score = second_candidate.guide_logmass + score_alpha * second_candidate.parity_logodds;
                if (profile_enabled) result.stats.profile_score_evals += 1ULL;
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
            if (model.collect_phase_timing) {
                result.stats.prune_time_s += now_seconds() - prune_started;
            }
            const std::uint64_t post_count = static_cast<std::uint64_t>(states.size());
            record_post_prune_state_count(result.stats, post_count);
            if (states.empty()) {
                result.stats.no_path_count = 1;
                result.stats.total_time_s = now_seconds() - total_started;
                result.ok = false;
                return result;
            }
            continue;
        }

        if (
            close_empty && toggle_finite && column.no_child_injective4 && column.toggle_has_new_active_bit
                && !disable_no_merge_transition
        ) {
            if (profile_enabled) result.stats.profile_no_merge_transition_columns += 1ULL;
            merged.reserve(states.size() * 2);
            for (const DualState4Local& parent : states) {
                const auto parity_pair = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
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
            if (profile_enabled) result.stats.profile_generic_merge_columns += 1ULL;
            for (const DualState4Local& parent : states) {
                const auto parity_pair = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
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
            if (profile_enabled) result.stats.profile_generic_merge_columns += 1ULL;
            for (const DualState4Local& parent : states) {
                const auto parity_pair = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
                Key4 no_key;
                fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
            }
        } else {
            if (profile_enabled) result.stats.profile_generic_merge_columns += 1ULL;
            for (const DualState4Local& parent : states) {
                const auto closure_acceptance =
                    closure_acceptance_active4(parent, column, syndrome, toggle_finite);
                const bool no_accepted = closure_acceptance.first;
                const bool toggle_accepted = closure_acceptance.second;

                Key4 no_key;
                Key4 toggle_key;
                if (no_accepted || toggle_accepted) {
                    fill_no_child_key_active4(no_key, parent, column, parent.key.logical);
                }
                if (toggle_accepted) {
                    toggle_key = no_key;
                    toggle_key.logical = logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs);
                    apply_active_toggle_to_child_active4(toggle_key, column);
                }

                std::pair<double, double> parity_pair;
                if (no_accepted || toggle_accepted) {
                    parity_pair = child_parities_active4(parent, column, syndrome, prepared_syndrome_pattern);
                }
                if (no_accepted) {
                    emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
                }
                if (toggle_accepted) {
                    emit_child(
                        toggle_key,
                        parent.logmass + p_no_const + p_tog_lo,
                        parent.guide_logmass + g_no_const + g_tog_lo,
                        parity_pair.second
                    );
                }
            }
        }
        if (model.collect_phase_timing) {
            result.stats.transition_time_s += now_seconds() - transition_started;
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

        const double prune_started = model.collect_phase_timing ? now_seconds() : 0.0;
        CandidateBetter better{&column, model.n_logical_limbs};
        auto better_index = [&](std::size_t lhs, std::size_t rhs) {
            return better(merged[lhs], merged[rhs]);
        };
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
        if (model.collect_phase_timing) {
            result.stats.prune_time_s += now_seconds() - prune_started;
        }

        const std::uint64_t post_count = static_cast<std::uint64_t>(states.size());
        record_post_prune_state_count(result.stats, post_count);
        if (states.empty()) {
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            result.ok = false;
            return result;
        }
    }

    // Terminal readout strictly uses state.logmass (exact unbiased physical prior P)!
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
DecodeResult decode_dual_compact4_with_workspace(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    DualCompact4Workspace& workspace
) {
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
    const bool profile_enabled = native_profile_enabled();

    states.clear();
    states.push_back(DualState4{State4{Key4{}, 0.0, 0.0}, 0.0});

    for (std::size_t column_index = 0; column_index < model.columns.size(); ++column_index) {
        const Column& column = model.columns[column_index];
        const double p_no_const = column.no_error_log_const;
        const double p_tog_lo = column.toggle_logodds;
        const double g_no_const = guide_no_error_log_const[column_index];
        const double g_tog_lo = guide_toggle_logodds[column_index];

        result.stats.processed_columns = static_cast<int>(column_index) + 1;
        merged.clear();
        merged.reserve(states.size() * 2);
        std::size_t merge_bucket_mask = 0;
        bool use_merge_index = false;

        auto emit_child = [&](const Key4& key, double phys_lm, double guide_lm, double parity_lo) {
            if (!use_merge_index) {
                for (DualCandidate4& existing : merged) {
                    if (key4_equal(existing.key, key, model.n_limbs)) {
                        existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_lm);
                        existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_lm);
                        return;
                    }
                }
                if (merged.size() < kLinearMergeLimit) {
                    merged.push_back(DualCandidate4{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()});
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
                        hash_key4_for_column(merged[index].key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
                    while (merge_bucket_generations[slot] == merge_generation) {
                        slot = (slot + 1U) & merge_bucket_mask;
                    }
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                }
                use_merge_index = true;
            }
            std::size_t slot = hash_key4_for_column(key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    const std::size_t index = merged.size();
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                    merged.push_back(DualCandidate4{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()});
                    return;
                }
                const std::size_t existing_index = merge_bucket_indices[slot];
                DualCandidate4& existing = merged[existing_index];
                if (key4_equal_for_column(existing.key, key, column, model.n_limbs)) {
                    existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_lm);
                    existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_lm);
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
            }
        };

        const bool toggle_finite = std::isfinite(p_tog_lo);
        result.stats.transition_evals +=
            static_cast<std::uint64_t>(states.size()) * static_cast<std::uint64_t>(toggle_finite ? 2 : 1);

        for (const DualState4& parent : states) {
            const auto closure_acceptance = closure_acceptance_sparse4(parent.key, column, syndrome, toggle_finite);
            const bool no_accepted = closure_acceptance.first;
            const bool toggle_accepted = closure_acceptance.second;
            if (!no_accepted && !toggle_accepted) continue;
            const auto parity_pair = child_parities_fast4(parent, column, syndrome);
            if (no_accepted) {
                Key4 no_key;
                fill_no_child_key4(no_key, parent.key, column, model.n_limbs, parent.key.logical);
                emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
            }
            if (toggle_accepted) {
                Key4 toggle_key;
                fill_toggle_child_key4(
                    toggle_key, parent.key, column, model.n_limbs,
                    logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs)
                );
                emit_child(
                    toggle_key,
                    parent.logmass + p_no_const + p_tog_lo,
                    parent.guide_logmass + g_no_const + g_tog_lo,
                    parity_pair.second
                );
            }
        }
        if (column.completion_constraint_enabled) {
            merged.erase(
                std::remove_if(merged.begin(), merged.end(), [&](const DualCandidate4& c) {
                    return !completion_constraint_accepts4(c.key, column, syndrome, model.n_limbs);
                }),
                merged.end()
            );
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
        DualCompact4CandidateBetter better{model.n_limbs};
        auto better_index = [&](std::size_t lhs, std::size_t rhs) { return better(merged[lhs], merged[rhs]); };
        prune_dual_candidates_generic(
            merged, K, Delta, score_alpha, score_mode,
            disable_one_pass_prune, one_pass_prune_min, disable_final_prune_sort,
            profile_enabled, survivor_indices, workspace.secondary_indices, workspace.kept_flags,
            result.stats, better_index
        );
        states.clear();
        states.reserve(survivor_indices.size());
        for (std::size_t idx : survivor_indices) {
            const DualCandidate4& s = merged[idx];
            states.push_back(DualState4{State4{s.key, s.phys_logmass, s.parity_logodds}, s.guide_logmass});
        }
        record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(states.size()));
        if (states.empty()) {
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            result.ok = false;
            return result;
        }
    }

    for (const DualState4& state : states) {
        if (!det4_zero(state.key, model.n_limbs)) continue;
        auto found = result.terminal_log_masses.find(state.key.logical);
        if (found == result.terminal_log_masses.end()) {
            result.terminal_log_masses[state.key.logical] = state.logmass;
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
DecodeResult decode_dual_full_with_workspace(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int score_mode,
    DualFullWorkspace& workspace
) {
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
    const bool profile_enabled = native_profile_enabled();

    states.clear();
    states.push_back(DualState{State{Key{}, 0.0, 0.0}, 0.0});
    KeyEqual key_equal{model.n_limbs};

    for (std::size_t column_index = 0; column_index < model.columns.size(); ++column_index) {
        const Column& column = model.columns[column_index];
        const double p_no_const = column.no_error_log_const;
        const double p_tog_lo = column.toggle_logodds;
        const double g_no_const = guide_no_error_log_const[column_index];
        const double g_tog_lo = guide_toggle_logodds[column_index];

        result.stats.processed_columns = static_cast<int>(column_index) + 1;
        merged.clear();
        merged.reserve(states.size() * 2);
        std::size_t merge_bucket_mask = 0;
        bool use_merge_index = false;

        auto emit_child = [&](const Key& key, double phys_lm, double guide_lm, double parity_lo) {
            if (!use_merge_index) {
                for (DualCandidate& existing : merged) {
                    if (key_equal(existing.key, key)) {
                        existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_lm);
                        existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_lm);
                        return;
                    }
                }
                if (merged.size() < kLinearMergeLimit) {
                    merged.push_back(DualCandidate{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()});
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
                        hash_key_for_column(merged[index].key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
                    while (merge_bucket_generations[slot] == merge_generation) {
                        slot = (slot + 1U) & merge_bucket_mask;
                    }
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                }
                use_merge_index = true;
            }
            std::size_t slot = hash_key_for_column(key, column, model.n_limbs, model.n_logical_limbs) & merge_bucket_mask;
            while (true) {
                if (merge_bucket_generations[slot] != merge_generation) {
                    const std::size_t index = merged.size();
                    merge_bucket_generations[slot] = merge_generation;
                    merge_bucket_indices[slot] = index;
                    merged.push_back(DualCandidate{key, phys_lm, guide_lm, parity_lo, -std::numeric_limits<double>::infinity()});
                    return;
                }
                const std::size_t existing_index = merge_bucket_indices[slot];
                DualCandidate& existing = merged[existing_index];
                if (key_equal_for_column(existing.key, key, column, model.n_limbs)) {
                    existing.phys_logmass = logaddexp_pair(existing.phys_logmass, phys_lm);
                    existing.guide_logmass = combine_guide_logmass<MaxGuideMerge>(existing.guide_logmass, guide_lm);
                    return;
                }
                slot = (slot + 1U) & merge_bucket_mask;
            }
        };

        const bool toggle_finite = std::isfinite(p_tog_lo);
        result.stats.transition_evals +=
            static_cast<std::uint64_t>(states.size()) * static_cast<std::uint64_t>(toggle_finite ? 2 : 1);

        for (const DualState& parent : states) {
            const auto closure_acceptance = closure_acceptance_sparse(parent.key, column, syndrome, toggle_finite);
            const bool no_accepted = closure_acceptance.first;
            const bool toggle_accepted = closure_acceptance.second;
            if (!no_accepted && !toggle_accepted) continue;
            const auto parity_pair = child_parities_fast(parent, column, syndrome);
            if (no_accepted) {
                Key no_key;
                fill_no_child_key(no_key, parent.key, column, model.n_limbs, parent.key.logical);
                emit_child(no_key, parent.logmass + p_no_const, parent.guide_logmass + g_no_const, parity_pair.first);
            }
            if (toggle_accepted) {
                Key toggle_key;
                fill_toggle_child_key(
                    toggle_key, parent.key, column, model.n_limbs,
                    logical_xor(parent.key.logical, column.toggle_logical, model.n_logical_limbs)
                );
                emit_child(
                    toggle_key,
                    parent.logmass + p_no_const + p_tog_lo,
                    parent.guide_logmass + g_no_const + g_tog_lo,
                    parity_pair.second
                );
            }
        }
        if (column.completion_constraint_enabled) {
            merged.erase(
                std::remove_if(merged.begin(), merged.end(), [&](const DualCandidate& c) {
                    return !completion_constraint_accepts(c.key, column, syndrome, model.n_limbs);
                }),
                merged.end()
            );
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
        DualFullCandidateBetter better{model.n_limbs};
        auto better_index = [&](std::size_t lhs, std::size_t rhs) { return better(merged[lhs], merged[rhs]); };
        prune_dual_candidates_generic(
            merged, K, Delta, score_alpha, score_mode,
            disable_one_pass_prune, one_pass_prune_min, disable_final_prune_sort,
            profile_enabled, survivor_indices, workspace.secondary_indices, workspace.kept_flags,
            result.stats, better_index
        );
        states.clear();
        states.reserve(survivor_indices.size());
        for (std::size_t idx : survivor_indices) {
            const DualCandidate& s = merged[idx];
            states.push_back(DualState{State{s.key, s.phys_logmass, s.parity_logodds}, s.guide_logmass});
        }
        record_post_prune_state_count(result.stats, static_cast<std::uint64_t>(states.size()));
        if (states.empty()) {
            result.stats.no_path_count = 1;
            result.stats.total_time_s = now_seconds() - total_started;
            result.ok = false;
            return result;
        }
    }

    for (const DualState& state : states) {
        if (!det_zero(state.key, model.n_limbs)) continue;
        auto found = result.terminal_log_masses.find(state.key.logical);
        if (found == result.terminal_log_masses.end()) {
            result.terminal_log_masses[state.key.logical] = state.logmass;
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
DecodeResult dispatch_dual_decode_typed(
    const NativeModel& model,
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
            return decode_dual_active4_with_workspace_impl<1, 4, MaxGuideMerge>(
                model, guide_no_error_log_const, guide_toggle_logodds,
                syndrome, K, Delta, score_alpha, score_mode, compact_ws.compact_detector4
            );
        }
        return decode_dual_active4_with_workspace_impl<1, kCompactLimbs, MaxGuideMerge>(
            model, guide_no_error_log_const, guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, compact_ws.compact_logical
        );
    }
    return decode_dual_active4_with_workspace_impl<kMaxLogicalLimbs, kCompactLimbs, MaxGuideMerge>(
        model, guide_no_error_log_const, guide_toggle_logodds,
        syndrome, K, Delta, score_alpha, score_mode, compact_ws
    );
}

DecodeResult decode_dual_native(
    const NativeModel& model,
    const std::vector<double>& guide_no_error_log_const,
    const std::vector<double>& guide_toggle_logodds,
    const std::array<std::uint64_t, kMaxLimbs>& syndrome,
    int K,
    double Delta,
    double score_alpha,
    int guide_merge_mode,
    int score_mode,
    DualCompact4Workspace& compact_ws,
    DualFullWorkspace& full_ws
) {
    if (K <= 0) throw std::runtime_error("K must be positive");
    if (!std::isfinite(Delta) || Delta < 0.0) throw std::runtime_error("Delta must be finite and non-negative");
    if (!std::isfinite(score_alpha) || score_alpha < 0.0) throw std::runtime_error("score_alpha must be finite and non-negative");
    if (guide_merge_mode != 0 && guide_merge_mode != 1) throw std::runtime_error("guide_merge_mode must be 0 (logsumexp) or 1 (max)");
    if (score_mode < 0 || score_mode > 2) throw std::runtime_error("score_mode must be 0, 1, or 2");
    if (guide_merge_mode == 1) {
        return dispatch_dual_decode_typed<true>(
            model, guide_no_error_log_const, guide_toggle_logodds,
            syndrome, K, Delta, score_alpha, score_mode, compact_ws, full_ws
        );
    }
    return dispatch_dual_decode_typed<false>(
        model, guide_no_error_log_const, guide_toggle_logodds,
        syndrome, K, Delta, score_alpha, score_mode, compact_ws, full_ws
    );
}

// ============================================================================
// Dense & Sparse Dual-Weight Model Handles (0-ULP Suffix & Prefix Updater)
// ============================================================================

struct DualGuidedModel {
    std::unique_ptr<NativeModel> model;
    std::mutex mutex;
    std::vector<double> even;
    std::vector<double> odd;
    std::vector<double> base_guide_no_error_log_const;
    std::vector<double> base_guide_toggle_logodds;
    std::vector<double> guide_no_error_log_const;
    std::vector<double> guide_toggle_logodds;
    DualCompact4Workspace compact_ws;
    DualFullWorkspace full_ws;
};

struct RowIncidence {
    int col_idx = -1;
    int before_term_idx = -1;
    int after_term_idx = -1;
    double base_even_after = 1.0;
    double base_odd_after = 0.0;
};

struct DualGuidedSparseModel {
    std::unique_ptr<NativeModel> model;
    std::mutex mutex;
    std::size_t n_orig_cols = 0;
    std::size_t n_rows = 0;
    std::vector<double> base_orig_prob;
    std::vector<double> base_col_prob;
    std::vector<double> cur_col_prob;

    // Physical-anchored baseline & per-call guided prefix log-weights
    std::vector<double> base_guide_no_error_log_const;
    std::vector<double> base_guide_toggle_logodds;
    std::vector<double> guide_no_error_log_const;
    std::vector<double> guide_toggle_logodds;

    std::vector<int> orig_offsets;
    std::vector<int> orig_fcols;
    std::vector<std::size_t> col_slot_offsets;
    std::vector<int> col_row_pos;
    std::vector<std::size_t> row_inc_starts;
    std::vector<RowIncidence> incidences;

    std::vector<std::size_t> col_before_offsets;
    std::vector<double> base_before_parity;
    std::vector<std::size_t> col_after_offsets;
    std::vector<double> base_after_parity;

    bool store_base_patterns = false;
    std::vector<std::size_t> col_pattern_offsets;
    std::vector<double> base_pattern_no;
    std::vector<double> base_pattern_toggle;

    std::vector<std::uint8_t> orig_seen_flag;
    std::vector<int> seen_orig_list;
    std::vector<int> changed_fcols;
    std::vector<int> row_max_changed_pos;
    std::vector<int> dirty_rows;
    std::vector<std::uint8_t> col_dirty_flag;
    std::vector<int> dirty_cols;

    DualCompact4Workspace compact_ws;
    DualFullWorkspace full_ws;
};

DualGuidedModel* guided_from_capsule(PyObject* capsule) {
    auto* pointer = static_cast<DualGuidedModel*>(PyCapsule_GetPointer(capsule, "dw_guided_dense_model"));
    if (pointer == nullptr) throw std::runtime_error("Invalid dual dense guided model capsule");
    return pointer;
}

void guided_destructor(PyObject* capsule) {
    delete static_cast<DualGuidedModel*>(PyCapsule_GetPointer(capsule, "dw_guided_dense_model"));
}

DualGuidedSparseModel* sparse_from_capsule(PyObject* capsule) {
    auto* pointer = static_cast<DualGuidedSparseModel*>(PyCapsule_GetPointer(capsule, "dw_guided_sparse_model"));
    if (pointer == nullptr) throw std::runtime_error("Invalid dual sparse guided model capsule");
    return pointer;
}

void sparse_destructor(PyObject* capsule) {
    delete static_cast<DualGuidedSparseModel*>(PyCapsule_GetPointer(capsule, "dw_guided_sparse_model"));
}

std::vector<double> parse_prob_sequence(PyObject* object, const NativeModel& model) {
    PyObject* sequence = PySequence_Fast(object, "Guide probabilities must be a sequence");
    if (sequence == nullptr) throw std::runtime_error("Guide probabilities must be a sequence");
    const auto length = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(sequence));
    std::vector<double> result(length);
    for (std::size_t i = 0; i < length; ++i) {
        result[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(sequence, static_cast<Py_ssize_t>(i)));
        if (PyErr_Occurred() || !std::isfinite(result[i]) || result[i] <= 0. || result[i] >= 1.) {
            Py_DECREF(sequence);
            throw std::runtime_error("Guide probabilities must be finite and strictly in (0, 1)");
        }
    }
    Py_DECREF(sequence);
    for (const auto& column : model.columns) {
        if (column.original_column_index < 0 || static_cast<std::size_t>(column.original_column_index) >= length)
            throw std::runtime_error("Guide probability array does not cover original column indices");
    }
    return result;
}

void parse_sparse_changes(PyObject* cols_obj, PyObject* probs_obj,
                          std::vector<int>& out_cols, std::vector<double>& out_probs) {
    Py_buffer cb{}, pb{};
    const bool c_buf_ok = (PyObject_GetBuffer(cols_obj, &cb, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0);
    const bool p_buf_ok = c_buf_ok && (PyObject_GetBuffer(probs_obj, &pb, PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) == 0);
    if (c_buf_ok && p_buf_ok && cb.ndim == 1 && pb.ndim == 1
        && cb.itemsize == sizeof(int) && (cb.format != nullptr && (std::strcmp(cb.format, "i") == 0 || std::strcmp(cb.format, "l") == 0))
        && pb.itemsize == sizeof(double) && (pb.format != nullptr && std::strcmp(pb.format, "d") == 0)) {
        const auto n = static_cast<std::size_t>(cb.shape[0]);
        if (static_cast<std::size_t>(pb.shape[0]) != n) {
            PyBuffer_Release(&cb);
            PyBuffer_Release(&pb);
            throw std::runtime_error("changed_cols and changed_q must have identical length");
        }
        out_cols.resize(n);
        out_probs.resize(n);
        if (n > 0) {
            std::memcpy(out_cols.data(), cb.buf, n * sizeof(int));
            std::memcpy(out_probs.data(), pb.buf, n * sizeof(double));
        }
        PyBuffer_Release(&cb);
        PyBuffer_Release(&pb);
        return;
    }
    if (c_buf_ok) PyBuffer_Release(&cb);
    if (p_buf_ok) PyBuffer_Release(&pb);
    PyErr_Clear();

    PyObject* cseq = PySequence_Fast(cols_obj, "changed_cols must be a sequence");
    if (!cseq) throw std::runtime_error("changed_cols must be a sequence");
    PyObject* pseq = PySequence_Fast(probs_obj, "changed_q must be a sequence");
    if (!pseq) {
        Py_DECREF(cseq);
        throw std::runtime_error("changed_q must be a sequence");
    }
    const auto n = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(cseq));
    if (static_cast<std::size_t>(PySequence_Fast_GET_SIZE(pseq)) != n) {
        Py_DECREF(cseq);
        Py_DECREF(pseq);
        throw std::runtime_error("changed_cols and changed_q must have identical length");
    }
    out_cols.resize(n);
    out_probs.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const long c = PyLong_AsLong(PySequence_Fast_GET_ITEM(cseq, static_cast<Py_ssize_t>(i)));
        const double q = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(pseq, static_cast<Py_ssize_t>(i)));
        if (PyErr_Occurred()) {
            Py_DECREF(cseq);
            Py_DECREF(pseq);
            throw std::runtime_error("Invalid sparse change entry");
        }
        out_cols[i] = static_cast<int>(c);
        out_probs[i] = q;
    }
    Py_DECREF(cseq);
    Py_DECREF(pseq);
}

void refresh_patterns_dense(Column& column) {
    auto& table = column.pattern_table;
    if (!table.enabled) return;
    std::array<double, 12> before{};
    std::array<double, 12> after{};
    for (int i = 0; i < table.row_count; ++i) {
        const auto& row = table.rows[static_cast<std::size_t>(i)];
        for (const auto& term : column.before_terms)
            if (term.limb == row.limb && term.bit == row.bit) before[i] += term.parity;
        for (const auto& term : column.after_terms)
            if (term.limb == row.limb && term.bit == row.bit) after[i] += term.parity;
    }
    fill_local_pattern_values(table, before, after, true);
}

void refresh_patterns_float(Column& column) {
    auto& table = column.pattern_table;
    if (!table.enabled) return;
    std::array<double, 12> before{};
    std::array<double, 12> after{};
    for (int i = 0; i < table.row_count; ++i) {
        const auto& row = table.rows[static_cast<std::size_t>(i)];
        for (const auto& term : column.before_terms)
            if (term.limb == row.limb && term.bit == row.bit) before[i] += term.parity;
        for (const auto& term : column.after_terms)
            if (term.limb == row.limb && term.bit == row.bit) after[i] += term.parity;
    }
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

void update_guide_dense(DualGuidedModel& handle, const std::vector<double>& probabilities, double gamma) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *handle.model;
    std::fill(handle.even.begin(), handle.even.end(), 1.);
    std::fill(handle.odd.begin(), handle.odd.end(), 0.);
    const double tiny = std::numeric_limits<double>::min();
    auto set_term = [&](RowTerm& term) {
        const auto row = static_cast<std::size_t>(term.limb * 64 + __builtin_ctzll(term.bit));
        term.parity = std::log(std::max(handle.odd[row], tiny)) - std::log(std::max(handle.even[row], tiny));
        term.parity_s1024 = quantize_metric(term.parity, 1024);
    };
    for (std::size_t reverse = model.columns.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
        auto& column = model.columns[index];
        for (auto& term : column.after_terms) set_term(term);
        const double q = probabilities[static_cast<std::size_t>(column.original_column_index)];
        compute_guided_column_weights(
            handle.base_guide_no_error_log_const[index],
            handle.base_guide_toggle_logodds[index],
            q,
            gamma,
            handle.guide_no_error_log_const[index],
            handle.guide_toggle_logodds[index]
        );
        for (int row : model.overlap_column_rows[index]) {
            const double e = handle.even[row];
            const double o = handle.odd[row];
            handle.even[row] = (1. - q) * e + q * o;
            handle.odd[row] = (1. - q) * o + q * e;
        }
        for (auto& term : column.before_terms) set_term(term);
        refresh_patterns_dense(column);
    }
}

void init_sparse_baseline_scan(DualGuidedSparseModel& h) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *h.model;
    std::vector<double> even(h.n_rows, 1.0);
    std::vector<double> odd(h.n_rows, 0.0);
    const double tiny = std::numeric_limits<double>::min();
    auto set_term = [&](RowTerm& term) {
        const auto row = static_cast<std::size_t>(term.limb * 64 + __builtin_ctzll(term.bit));
        term.parity = std::log(std::max(odd[row], tiny)) - std::log(std::max(even[row], tiny));
        term.parity_s1024 = quantize_metric(term.parity, 1024);
    };
    for (std::size_t reverse = model.columns.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
        auto& column = model.columns[index];
        for (auto& term : column.after_terms) set_term(term);
        const double p = h.base_col_prob[index];
        const auto& rows = model.overlap_column_rows[index];
        const std::size_t slot_base = h.col_slot_offsets[index];
        for (std::size_t s = 0; s < rows.size(); ++s) {
            const int row = rows[s];
            const int pos = h.col_row_pos[slot_base + s];
            auto& inc = h.incidences[h.row_inc_starts[static_cast<std::size_t>(row)] + static_cast<std::size_t>(pos)];
            const double e = even[static_cast<std::size_t>(row)];
            const double o = odd[static_cast<std::size_t>(row)];
            inc.base_even_after = e;
            inc.base_odd_after = o;
            even[static_cast<std::size_t>(row)] = (1. - p) * e + p * o;
            odd[static_cast<std::size_t>(row)] = (1. - p) * o + p * e;
        }
        for (auto& term : column.before_terms) set_term(term);
        refresh_patterns_dense(column);
    }
}

inline void assign_row_term_parity(std::vector<RowTerm>& terms, int term_idx, int row, double parity,
                                   int col_idx, DualGuidedSparseModel& h) {
    if (term_idx == -1) return;
    if (term_idx >= 0) {
        terms[static_cast<std::size_t>(term_idx)].parity = parity;
    } else {
        const int limb = row / 64;
        const std::uint64_t bit = std::uint64_t{1} << (row % 64);
        for (auto& t : terms) {
            if (t.limb == limb && t.bit == bit) t.parity = parity;
        }
    }
    if (!h.col_dirty_flag[static_cast<std::size_t>(col_idx)]) {
        h.col_dirty_flag[static_cast<std::size_t>(col_idx)] = 1;
        h.dirty_cols.push_back(col_idx);
    }
}

void update_dirty_rows_fp_strict(DualGuidedSparseModel& h) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto& model = *h.model;
    const double tiny = std::numeric_limits<double>::min();
    for (int row : h.dirty_rows) {
        const int max_pos = h.row_max_changed_pos[static_cast<std::size_t>(row)];
        if (max_pos < 0) continue;
        const std::size_t row_base = h.row_inc_starts[static_cast<std::size_t>(row)];
        const auto& top_inc = h.incidences[row_base + static_cast<std::size_t>(max_pos)];
        double e = top_inc.base_even_after;
        double o = top_inc.base_odd_after;
        {
            const double p = h.cur_col_prob[static_cast<std::size_t>(top_inc.col_idx)];
            const double next_e = (1. - p) * e + p * o;
            const double next_o = (1. - p) * o + p * e;
            e = next_e;
            o = next_o;
            const double parity = std::log(std::max(o, tiny)) - std::log(std::max(e, tiny));
            assign_row_term_parity(
                model.columns[static_cast<std::size_t>(top_inc.col_idx)].before_terms,
                top_inc.before_term_idx, row, parity, top_inc.col_idx, h
            );
        }
        for (int pos = max_pos - 1; pos >= 0; --pos) {
            const auto& inc = h.incidences[row_base + static_cast<std::size_t>(pos)];
            auto& column = model.columns[static_cast<std::size_t>(inc.col_idx)];
            const double after_parity = std::log(std::max(o, tiny)) - std::log(std::max(e, tiny));
            assign_row_term_parity(column.after_terms, inc.after_term_idx, row, after_parity, inc.col_idx, h);
            const double p = h.cur_col_prob[static_cast<std::size_t>(inc.col_idx)];
            const double next_e = (1. - p) * e + p * o;
            const double next_o = (1. - p) * o + p * e;
            e = next_e;
            o = next_o;
            const double before_parity = std::log(std::max(o, tiny)) - std::log(std::max(e, tiny));
            assign_row_term_parity(column.before_terms, inc.before_term_idx, row, before_parity, inc.col_idx, h);
        }
    }
}

void apply_sparse_guide(DualGuidedSparseModel& h, const std::vector<int>& changed_orig,
                        const std::vector<double>& changed_probs, double gamma) {
    if (!std::isfinite(gamma) || gamma < 0.0) {
        throw std::runtime_error("gamma must be finite and non-negative");
    }
    h.seen_orig_list.clear();
    h.changed_fcols.clear();
    h.dirty_rows.clear();
    h.dirty_cols.clear();
    for (std::size_t idx = 0; idx < changed_orig.size(); ++idx) {
        const int orig = changed_orig[idx];
        const double q = changed_probs[idx];
        if (orig < 0 || static_cast<std::size_t>(orig) >= h.n_orig_cols) {
            throw std::runtime_error("changed_cols index out of range");
        }
        if (!std::isfinite(q) || q <= 0. || q >= 1.) {
            throw std::runtime_error("changed_q entry must be finite and strictly in (0, 1)");
        }
        if (h.orig_seen_flag[static_cast<std::size_t>(orig)]) {
            throw std::runtime_error("Duplicate column index in changed_cols");
        }
        h.orig_seen_flag[static_cast<std::size_t>(orig)] = 1;
        h.seen_orig_list.push_back(orig);
        if (q == h.base_orig_prob[static_cast<std::size_t>(orig)]) continue;
        for (int k = h.orig_offsets[static_cast<std::size_t>(orig)];
             k < h.orig_offsets[static_cast<std::size_t>(orig) + 1]; ++k) {
            const int fc = h.orig_fcols[static_cast<std::size_t>(k)];
            const auto fidx = static_cast<std::size_t>(fc);
            h.changed_fcols.push_back(fc);
            h.cur_col_prob[fidx] = q;
            if (gamma != 0.0) {
                compute_guided_column_weights(
                    h.base_guide_no_error_log_const[fidx],
                    h.base_guide_toggle_logodds[fidx],
                    q,
                    gamma,
                    h.guide_no_error_log_const[fidx],
                    h.guide_toggle_logodds[fidx]
                );
            }
            const auto& rows = h.model->overlap_column_rows[fidx];
            const std::size_t slot_base = h.col_slot_offsets[fidx];
            for (std::size_t s = 0; s < rows.size(); ++s) {
                const int r = rows[s];
                const int pos = h.col_row_pos[slot_base + s];
                if (h.row_max_changed_pos[static_cast<std::size_t>(r)] < 0) {
                    h.dirty_rows.push_back(r);
                }
                if (pos > h.row_max_changed_pos[static_cast<std::size_t>(r)]) {
                    h.row_max_changed_pos[static_cast<std::size_t>(r)] = pos;
                }
            }
        }
    }
    update_dirty_rows_fp_strict(h);
    for (int fc : h.dirty_cols) {
        refresh_patterns_float(h.model->columns[static_cast<std::size_t>(fc)]);
    }
}

void restore_sparse_guide(DualGuidedSparseModel& h) noexcept {
    auto& model = *h.model;
    for (int orig : h.seen_orig_list) {
        h.orig_seen_flag[static_cast<std::size_t>(orig)] = 0;
    }
    h.seen_orig_list.clear();
    for (int fc : h.changed_fcols) {
        const auto fidx = static_cast<std::size_t>(fc);
        h.cur_col_prob[fidx] = h.base_col_prob[fidx];
        h.guide_no_error_log_const[fidx] = h.base_guide_no_error_log_const[fidx];
        h.guide_toggle_logodds[fidx] = h.base_guide_toggle_logodds[fidx];
    }
    h.changed_fcols.clear();
    for (int r : h.dirty_rows) {
        h.row_max_changed_pos[static_cast<std::size_t>(r)] = -1;
    }
    h.dirty_rows.clear();
    for (int fc : h.dirty_cols) {
        const auto cidx = static_cast<std::size_t>(fc);
        h.col_dirty_flag[cidx] = 0;
        auto& column = model.columns[cidx];
        const std::size_t b_off = h.col_before_offsets[cidx];
        for (std::size_t j = 0; j < column.before_terms.size(); ++j) {
            column.before_terms[j].parity = h.base_before_parity[b_off + j];
        }
        const std::size_t a_off = h.col_after_offsets[cidx];
        for (std::size_t j = 0; j < column.after_terms.size(); ++j) {
            column.after_terms[j].parity = h.base_after_parity[a_off + j];
        }
        if (column.pattern_table.enabled) {
            if (h.store_base_patterns) {
                const std::size_t size = std::size_t{1} << column.pattern_table.row_count;
                const std::size_t p_off = h.col_pattern_offsets[cidx];
                double* no_dst = column.pattern_table.small_enabled
                    ? column.pattern_table.no_delta_small.data()
                    : column.pattern_table.no_delta.data();
                double* tg_dst = column.pattern_table.small_enabled
                    ? column.pattern_table.toggle_delta_small.data()
                    : column.pattern_table.toggle_delta.data();
                std::memcpy(no_dst, h.base_pattern_no.data() + p_off, size * sizeof(double));
                std::memcpy(tg_dst, h.base_pattern_toggle.data() + p_off, size * sizeof(double));
            } else {
                refresh_patterns_float(column);
            }
        }
    }
    h.dirty_cols.clear();
}

struct SparseRestoreGuard {
    DualGuidedSparseModel& h;
    double* restore_seconds_out = nullptr;
    ~SparseRestoreGuard() {
        const double t0 = now_seconds();
        restore_sparse_guide(h);
        if (restore_seconds_out != nullptr) *restore_seconds_out = now_seconds() - t0;
    }
};

int find_term_index(const std::vector<RowTerm>& terms, int row) {
    const int limb = row / 64;
    const std::uint64_t bit = std::uint64_t{1} << (row % 64);
    int found = -1;
    int count = 0;
    for (std::size_t i = 0; i < terms.size(); ++i) {
        if (terms[i].limb == limb && terms[i].bit == bit) {
            found = static_cast<int>(i);
            ++count;
        }
    }
    if (count == 0) return -1;
    if (count == 1) return found;
    return -2;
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

PyObject* py_make_guided_sparse_model(PyObject*, PyObject* args) {
    PyObject *spec = nullptr, *base_probs_obj = nullptr;
    if (!PyArg_ParseTuple(args, "OO", &spec, &base_probs_obj)) return nullptr;
    try {
        auto h = std::make_unique<DualGuidedSparseModel>();
        h->model = parse_model(spec);
        auto& model = *h->model;
        if (!model.overlap_cache_ready) populate_native_model_overlap_cache(model);
        for (const auto& column : model.columns) {
            for (const auto* terms : {&column.before_terms, &column.after_terms})
                for (const auto& term : *terms)
                    if ((column.toggle_detector[term.limb] & term.bit) != term.bit)
                        throw std::runtime_error("Independent guide cannot update untouched-row potentials");
        }
        h->base_orig_prob = parse_prob_sequence(base_probs_obj, model);
        h->n_orig_cols = h->base_orig_prob.size();
        h->n_rows = model.overlap_detector_columns.size();
        const std::size_t n_cols = model.columns.size();

        h->base_col_prob.resize(n_cols);
        h->base_guide_no_error_log_const.resize(n_cols);
        h->base_guide_toggle_logodds.resize(n_cols);
        h->orig_offsets.assign(h->n_orig_cols + 1, 0);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto orig = static_cast<std::size_t>(model.columns[i].original_column_index);
            h->base_col_prob[i] = h->base_orig_prob[orig];
            h->base_guide_no_error_log_const[i] = model.columns[i].no_error_log_const;
            h->base_guide_toggle_logodds[i] = model.columns[i].toggle_logodds;
            ++h->orig_offsets[orig + 1];
        }
        h->cur_col_prob = h->base_col_prob;
        h->guide_no_error_log_const = h->base_guide_no_error_log_const;
        h->guide_toggle_logodds = h->base_guide_toggle_logodds;

        for (std::size_t o = 0; o < h->n_orig_cols; ++o) {
            h->orig_offsets[o + 1] += h->orig_offsets[o];
        }
        auto next_orig = h->orig_offsets;
        h->orig_fcols.resize(n_cols);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto orig = static_cast<std::size_t>(model.columns[i].original_column_index);
            h->orig_fcols[static_cast<std::size_t>(next_orig[orig]++)] = static_cast<int>(i);
        }

        h->row_inc_starts.assign(h->n_rows + 1, 0);
        for (std::size_t r = 0; r < h->n_rows; ++r) {
            h->row_inc_starts[r + 1] = h->row_inc_starts[r] + model.overlap_detector_columns[r].size();
        }
        h->incidences.resize(h->row_inc_starts[h->n_rows]);
        std::vector<int> row_cursor(h->n_rows, 0);
        h->col_slot_offsets.assign(n_cols + 1, 0);
        for (std::size_t i = 0; i < n_cols; ++i) {
            h->col_slot_offsets[i + 1] = h->col_slot_offsets[i] + model.overlap_column_rows[i].size();
        }
        h->col_row_pos.resize(h->col_slot_offsets[n_cols]);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto& col = model.columns[i];
            const auto& rows = model.overlap_column_rows[i];
            const std::size_t slot_base = h->col_slot_offsets[i];
            for (std::size_t s = 0; s < rows.size(); ++s) {
                const int r = rows[s];
                const int pos = row_cursor[static_cast<std::size_t>(r)]++;
                h->col_row_pos[slot_base + s] = pos;
                auto& inc = h->incidences[h->row_inc_starts[static_cast<std::size_t>(r)] + static_cast<std::size_t>(pos)];
                inc.col_idx = static_cast<int>(i);
                inc.before_term_idx = find_term_index(col.before_terms, r);
                inc.after_term_idx = find_term_index(col.after_terms, r);
            }
        }

        init_sparse_baseline_scan(*h);

        h->col_before_offsets.assign(n_cols + 1, 0);
        h->col_after_offsets.assign(n_cols + 1, 0);
        h->col_pattern_offsets.assign(n_cols + 1, 0);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto& col = model.columns[i];
            h->col_before_offsets[i + 1] = h->col_before_offsets[i] + col.before_terms.size();
            h->col_after_offsets[i + 1] = h->col_after_offsets[i] + col.after_terms.size();
            const std::size_t psize = col.pattern_table.enabled ? (std::size_t{1} << col.pattern_table.row_count) : 0U;
            h->col_pattern_offsets[i + 1] = h->col_pattern_offsets[i] + psize;
        }
        h->base_before_parity.resize(h->col_before_offsets[n_cols]);
        h->base_after_parity.resize(h->col_after_offsets[n_cols]);
        for (std::size_t i = 0; i < n_cols; ++i) {
            const auto& col = model.columns[i];
            for (std::size_t j = 0; j < col.before_terms.size(); ++j)
                h->base_before_parity[h->col_before_offsets[i] + j] = col.before_terms[j].parity;
            for (std::size_t j = 0; j < col.after_terms.size(); ++j)
                h->base_after_parity[h->col_after_offsets[i] + j] = col.after_terms[j].parity;
        }
        const std::size_t total_pattern_entries = h->col_pattern_offsets[n_cols];
        if (total_pattern_entries * 2U * sizeof(double) <= (320ULL << 20)) {
            h->store_base_patterns = true;
            h->base_pattern_no.resize(total_pattern_entries);
            h->base_pattern_toggle.resize(total_pattern_entries);
            for (std::size_t i = 0; i < n_cols; ++i) {
                const auto& table = model.columns[i].pattern_table;
                if (!table.enabled) continue;
                const std::size_t size = std::size_t{1} << table.row_count;
                const std::size_t off = h->col_pattern_offsets[i];
                const double* no_src = table.small_enabled ? table.no_delta_small.data() : table.no_delta.data();
                const double* tg_src = table.small_enabled ? table.toggle_delta_small.data() : table.toggle_delta.data();
                std::memcpy(h->base_pattern_no.data() + off, no_src, size * sizeof(double));
                std::memcpy(h->base_pattern_toggle.data() + off, tg_src, size * sizeof(double));
            }
        }

        h->orig_seen_flag.assign(h->n_orig_cols, 0);
        h->seen_orig_list.reserve(1024);
        h->changed_fcols.reserve(1024);
        h->row_max_changed_pos.assign(h->n_rows, -1);
        h->dirty_rows.reserve(h->n_rows);
        h->col_dirty_flag.assign(n_cols, 0);
        h->dirty_cols.reserve(n_cols);

        return PyCapsule_New(h.release(), "dw_guided_sparse_model", sparse_destructor);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* py_sparse_model_info(PyObject*, PyObject* args) {
    PyObject* capsule = nullptr;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    try {
        auto* h = sparse_from_capsule(capsule);
        PyObject* borrowed = PyCapsule_New(h->model.get(), "frontier_fast_native_model", nullptr);
        if (!borrowed) return nullptr;
        PyObject* inner = PyTuple_Pack(1, borrowed);
        Py_DECREF(borrowed);
        if (!inner) return nullptr;
        PyObject* result = py_model_info(nullptr, inner);
        Py_DECREF(inner);
        if (!result) return nullptr;
        dict_set_steal(result, "store_base_patterns", PyBool_FromLong(h->store_base_patterns ? 1 : 0));
        dict_set_steal(result, "pattern_snapshot_bytes",
                       PyLong_FromSize_t(h->store_base_patterns ? h->col_pattern_offsets.back() * 2U * sizeof(double) : 0U));
        dict_set_steal(result, "dual_state4_1_4_bytes", PyLong_FromSize_t(sizeof(DualState4T<1, 4>)));
        return result;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* py_guided_model_info(PyObject*, PyObject* args) {
    PyObject* capsule = nullptr;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    try {
        auto* handle = guided_from_capsule(capsule);
        PyObject* borrowed = PyCapsule_New(handle->model.get(), "frontier_fast_native_model", nullptr);
        if (!borrowed) return nullptr;
        PyObject* inner = PyTuple_Pack(1, borrowed);
        Py_DECREF(borrowed);
        if (!inner) return nullptr;
        PyObject* result = py_model_info(nullptr, inner);
        Py_DECREF(inner);
        return result;
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* py_decode_guided(PyObject*, PyObject* args) {
    PyObject *capsule = nullptr, *syndrome_object = nullptr, *probability_object = nullptr;
    int k = 0, guide_merge_mode = 0, score_mode = 0;
    double delta = 0., alpha = .8, gamma = 0.0;
    if (!PyArg_ParseTuple(args, "OOOidd|dii",
                          &capsule, &syndrome_object, &probability_object,
                          &k, &delta, &alpha, &gamma, &guide_merge_mode, &score_mode))
        return nullptr;
    try {
        auto* handle = guided_from_capsule(capsule);
        auto probabilities = parse_prob_sequence(probability_object, *handle->model);
        auto syndrome = parse_syndrome_limbs(syndrome_object, handle->model->n_limbs);
        DecodeResult result;
        double update_seconds = 0.;
        std::exception_ptr failure;
        {
            Py_BEGIN_ALLOW_THREADS
            try {
                std::lock_guard<std::mutex> lock(handle->mutex);
                const double start = now_seconds();
                update_guide_dense(*handle, probabilities, gamma);
                update_seconds = now_seconds() - start;
                result = decode_dual_native(
                    *handle->model, handle->guide_no_error_log_const, handle->guide_toggle_logodds,
                    syndrome, k, delta, alpha, guide_merge_mode, score_mode,
                    handle->compact_ws, handle->full_ws
                );
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);
        PyObject* payload = result_to_dict(result, handle->model->n_logical_limbs);
        if (!payload) return nullptr;
        return Py_BuildValue("Nd", payload, update_seconds);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* py_decode_guided_sparse(PyObject*, PyObject* args) {
    PyObject *capsule = nullptr, *syndrome_object = nullptr, *cols_obj = nullptr, *probs_obj = nullptr;
    int k = 0, guide_merge_mode = 0, score_mode = 0;
    double delta = 0., alpha = .6, gamma = 0.0;
    if (!PyArg_ParseTuple(args, "OOOOidd|dii",
                          &capsule, &syndrome_object, &cols_obj, &probs_obj,
                          &k, &delta, &alpha, &gamma, &guide_merge_mode, &score_mode))
        return nullptr;
    try {
        auto* h = sparse_from_capsule(capsule);
        std::vector<int> changed_cols;
        std::vector<double> changed_probs;
        parse_sparse_changes(cols_obj, probs_obj, changed_cols, changed_probs);
        auto syndrome = parse_syndrome_limbs(syndrome_object, h->model->n_limbs);
        DecodeResult result;
        double apply_seconds = 0., restore_seconds = 0.;
        std::size_t n_dirty_rows = 0, n_dirty_cols = 0, n_changed_fcols = 0;
        std::exception_ptr failure;
        {
            Py_BEGIN_ALLOW_THREADS
            try {
                std::lock_guard<std::mutex> lock(h->mutex);
                {
                    SparseRestoreGuard guard{*h, &restore_seconds};
                    const double start = now_seconds();
                    apply_sparse_guide(*h, changed_cols, changed_probs, gamma);
                    apply_seconds = now_seconds() - start;
                    n_dirty_rows = h->dirty_rows.size();
                    n_dirty_cols = h->dirty_cols.size();
                    n_changed_fcols = h->changed_fcols.size();
                    result = decode_dual_native(
                        *h->model, h->guide_no_error_log_const, h->guide_toggle_logodds,
                        syndrome, k, delta, alpha, guide_merge_mode, score_mode,
                        h->compact_ws, h->full_ws
                    );
                }
            } catch (...) { failure = std::current_exception(); }
            Py_END_ALLOW_THREADS
        }
        if (failure) std::rethrow_exception(failure);
        PyObject* payload = result_to_dict(result, h->model->n_logical_limbs);
        if (!payload) return nullptr;
        const double total_update_seconds = apply_seconds + restore_seconds;
        PyObject* meta = Py_BuildValue(
            "{s:d,s:d,s:d,s:n,s:n,s:n,s:d,s:i,s:i}",
            "apply_wall_s", apply_seconds,
            "restore_wall_s", restore_seconds,
            "total_update_wall_s", total_update_seconds,
            "changed_columns", static_cast<Py_ssize_t>(n_changed_fcols),
            "dirty_rows", static_cast<Py_ssize_t>(n_dirty_rows),
            "dirty_columns", static_cast<Py_ssize_t>(n_dirty_cols),
            "gamma", gamma,
            "guide_merge_mode", guide_merge_mode,
            "score_mode", score_mode
        );
        if (!meta) {
            Py_DECREF(payload);
            return nullptr;
        }
        return Py_BuildValue("NdN", payload, total_update_seconds, meta);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* snapshot_dual_sparse_weights(const DualGuidedSparseModel& h) {
    const auto& model = *h.model;
    PyObject* output = PyList_New(static_cast<Py_ssize_t>(model.columns.size()));
    if (!output) return nullptr;
    for (std::size_t i = 0; i < model.columns.size(); ++i) {
        const auto& column = model.columns[i];
        PyObject* before = PyList_New(static_cast<Py_ssize_t>(column.before_terms.size()));
        PyObject* after = PyList_New(static_cast<Py_ssize_t>(column.after_terms.size()));
        for (std::size_t j = 0; j < column.before_terms.size(); ++j)
            PyList_SET_ITEM(before, static_cast<Py_ssize_t>(j), PyFloat_FromDouble(column.before_terms[j].parity));
        for (std::size_t j = 0; j < column.after_terms.size(); ++j)
            PyList_SET_ITEM(after, static_cast<Py_ssize_t>(j), PyFloat_FromDouble(column.after_terms[j].parity));
        PyList_SET_ITEM(
            output,
            static_cast<Py_ssize_t>(i),
            Py_BuildValue("NNdd", before, after, h.guide_no_error_log_const[i], h.guide_toggle_logodds[i])
        );
    }
    return output;
}

PyObject* py_guided_sparse_weights(PyObject*, PyObject* args) {
    PyObject *capsule = nullptr, *cols_obj = nullptr, *probs_obj = nullptr;
    double gamma = 0.0;
    if (!PyArg_ParseTuple(args, "OOO|d", &capsule, &cols_obj, &probs_obj, &gamma)) return nullptr;
    try {
        auto* h = sparse_from_capsule(capsule);
        std::vector<int> changed_cols;
        std::vector<double> changed_probs;
        parse_sparse_changes(cols_obj, probs_obj, changed_cols, changed_probs);
        std::lock_guard<std::mutex> lock(h->mutex);
        SparseRestoreGuard guard{*h, nullptr};
        apply_sparse_guide(*h, changed_cols, changed_probs, gamma);
        return snapshot_dual_sparse_weights(*h);
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyMethodDef dw_guided_methods[] = {
    {"make_guided_model", py_make_guided_model, METH_VARARGS, "Create private dual-weight dense guide model."},
    {"guided_model_info", py_guided_model_info, METH_VARARGS, "Read dual-weight dense guide model info."},
    {"decode_guided", py_decode_guided, METH_VARARGS, "Dense future+prefix dual-weight Frontier decode."},
    {"make_guided_sparse_model", py_make_guided_sparse_model, METH_VARARGS, "Create private dual-weight sparse guide model anchored at physical priors."},
    {"sparse_model_info", py_sparse_model_info, METH_VARARGS, "Read dual-weight sparse guide model info."},
    {"decode_guided_sparse", py_decode_guided_sparse, METH_VARARGS, "Sparse incremental future+prefix dual-weight Frontier decode + exact 0-ULP restore."},
    {"guided_sparse_weights", py_guided_sparse_weights, METH_VARARGS, "Diagnostic sparse parity and guided prefix weights (restores baseline on exit)."},
    {nullptr, nullptr, 0, nullptr}
};

} // namespace

PyMODINIT_FUNC PyInit__dual_weight_guided_native(void) {
    module.m_name = "_dual_weight_guided_native";
    PyObject* result = PyModule_Create(&module);
    if (result && PyModule_AddFunctions(result, dw_guided_methods) < 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
