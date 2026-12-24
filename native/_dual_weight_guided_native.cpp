// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Modified 2026-12-24 for QEDO. Share the dense model and dual-weight helpers.
#include "_frontier_fast_native.cpp"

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

// ============================================================================
// Dense dual-weight model handle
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

DualGuidedModel* guided_from_capsule(PyObject* capsule) {
    auto* pointer = static_cast<DualGuidedModel*>(PyCapsule_GetPointer(capsule, "dw_guided_dense_model"));
    if (pointer == nullptr) throw std::runtime_error("Invalid dual dense guided model capsule");
    return pointer;
}

void guided_destructor(PyObject* capsule) {
    delete static_cast<DualGuidedModel*>(PyCapsule_GetPointer(capsule, "dw_guided_dense_model"));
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
