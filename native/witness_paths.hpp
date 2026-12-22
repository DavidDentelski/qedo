// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gf_v2 {

// One sweep of representative reconstruction. Arena index zero is the empty
// path. A pending candidate has a parent index and one bit for this column.
// Only the merge buffer holds pending values. All frontier roots are indices.
template <class Node>
class WitnessPaths {
    using Index = std::uint32_t;
    static constexpr Index toggle = Index{1} << 31;
    static constexpr std::size_t interval = 1U << 20;

    std::vector<Node>& arena;
    std::vector<Index> remap, chain;
    std::vector<Node> live;
    std::size_t next_compaction = interval;

public:
    explicit WitnessPaths(std::vector<Node>& nodes) : arena(nodes) {}

    static Index checked_index(std::size_t size) {
        if (size >= toggle) {
            throw std::overflow_error("Witness path index exceeds the 31-bit limit");
        }
        return static_cast<Index>(size);
    }

    Index append(Index parent, int column) {
        const Index id = checked_index(arena.size());
        arena.push_back(Node{parent, static_cast<std::int32_t>(column)});
        return id;
    }

    static Index pending(Index parent, bool toggled) {
        return toggled ? parent | toggle : parent;
    }

    Index retain(Index candidate, int column) {
        return (candidate & toggle) ? append(candidate & ~toggle, column) : candidate;
    }

    // Between columns, only the current frontier can reach a live path.
    // Copy shared prefixes once, parent first, without recursing on long paths.
    void compact_if_needed(std::vector<Index>& roots) {
        if (arena.size() < next_compaction) return;

        remap.assign(arena.size(), 0);
        live.clear();
        live.push_back(arena[0]);
        for (Index& root : roots) {
            Index i = root;
            while (i != 0 && remap[i] == 0) {
                chain.push_back(i);
                i = arena[i].parent;
            }
            while (!chain.empty()) {
                i = chain.back();
                chain.pop_back();
                Node node = arena[i];
                node.parent = remap[node.parent];
                remap[i] = checked_index(live.size());
                live.push_back(node);
            }
            root = remap[root];
        }
        arena.swap(live);
        next_compaction = arena.size() + interval;
    }
};

}  // namespace gf_v2
