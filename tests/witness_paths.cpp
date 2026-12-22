// SPDX-License-Identifier: AGPL-3.0-only
#include "witness_paths.hpp"

#include <cassert>

struct Node {
    std::uint32_t parent;
    std::int32_t orig_col;
};

int main() {
    using Paths = gf_v2::WitnessPaths<Node>;
    constexpr std::size_t limit = std::size_t{1} << 31;
    assert(Paths::checked_index(limit - 1) == limit - 1);
    for (auto size : {limit, 2 * limit}) {
        try {
            Paths::checked_index(size);
            return 1;  // Overflow must be rejected before narrowing to uint32_t.
        } catch (const std::overflow_error&) {
        }
    }

    std::vector<Node> arena{{0, -1}};
    Paths paths(arena);
    paths.append(0, 99);  // Unreachable prefix.
    const auto prefix = paths.append(0, 10);
    const auto pending = paths.pending(prefix, true);
    assert(paths.retain(paths.pending(prefix, false), 11) == prefix);
    assert(arena.size() == 3);
    const auto left = paths.retain(pending, 12);
    const auto right = paths.append(prefix, 13);
    std::vector<std::uint32_t> roots{right, left, right, 0, prefix};

    // Cross the real compaction threshold with dead branches. Repeated roots
    // and a shared ancestor must still refer to the same nodes afterwards.
    arena.resize(1U << 20, Node{prefix, 99});
    paths.compact_if_needed(roots);
    assert(arena.size() == 4 && roots[0] == roots[2] && roots[3] == 0);
    assert(arena[roots[0]].orig_col == 13 && arena[roots[1]].orig_col == 12);
    assert(arena[roots[0]].parent == roots[4] && arena[roots[1]].parent == roots[4]);
    assert(arena[roots[4]].orig_col == 10 && arena[roots[4]].parent == 0);
    assert(arena[0].orig_col == -1 && arena[0].parent == 0);

    // Reuse the scratch buffers after the reachable set changes.
    roots = {paths.retain(paths.pending(roots[1], true), 14)};
    arena.resize(arena.size() + (1U << 20), Node{0, 99});
    paths.compact_if_needed(roots);
    assert(arena.size() == 4);
    auto node = roots[0];
    for (int col : {14, 12, 10}) {
        assert(arena[node].orig_col == col);
        node = arena[node].parent;
    }
    assert(node == 0);
}
