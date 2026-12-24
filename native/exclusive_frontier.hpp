// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Inria
// Audit sweep for groups of mutually exclusive outcomes, adapted from
// guided_v2_core.hpp. Each group is one categorical variable whose outcome 0
// is "no event". Path mass is always the product of physical probabilities;
// BP only orders and ranks. Included by _guided_frontier_native.cpp after
// puremass_v3_core.hpp (shared pruning) and witness_paths.hpp.
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace exclusive {
using Id = std::uint32_t;
using Byte = std::uint8_t;
using Word = std::uint64_t;
using Distribution = std::array<double, 16>;

struct Outcome {
    double p, logp;
    int frame, column;  // column -1 for the null outcome
    Word hash;
    std::vector<int> checks;
};

struct Edge {
    int group, check;
    std::vector<Byte> toggle;
    double message = 0, pending = 0;
};

struct Touch {
    int block;
    std::vector<Byte> toggle;  // block pattern flipped by each outcome
    std::vector<int> edges;
    std::vector<double> external;
};

struct Group {
    std::vector<Outcome> choices;
    std::vector<Touch> touches;
    std::vector<double> post;
    int reference = 0, decision = 0;
};

struct Block {
    std::vector<std::pair<int, int>> occurrences;
    std::vector<int> neighborhood;
    int size = 0, local = INT_MAX, global = INT_MAX;
    double cost = INFINITY;
};

// XOR of per-bit tokens is only a hash-table probe. Equality is always
// checked on the full residual and frame.
inline Word token(Word i) {
    Word x = i + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Graph {
    int bits = 0;
    std::vector<Group> groups;
    std::vector<Edge> edges;
    std::vector<std::vector<int>> rows;
    std::vector<Block> blocks;
    std::vector<int> block_id, bit;
    std::vector<Byte> syndrome;
    std::array<std::vector<int>, 2> order;

    void prepare() {
        std::vector<int> edge_index(rows.size(), -1), occ(blocks.size(), -1);
        for (int j = 0; j < int(groups.size()); ++j) {
            auto& group = groups[j];
            const int n = int(group.choices.size());
            for (int a = 0; a < n; ++a) {
                auto& v = group.choices[a];
                group.post.push_back(v.logp);
                if (v.p > group.choices[group.reference].p) group.reference = a;
                if (!v.p) continue;
                for (int d : v.checks) {
                    const int b = block_id[d];
                    if (occ[b] < 0) {
                        occ[b] = int(group.touches.size());
                        blocks[b].occurrences.emplace_back(j, occ[b]);
                        group.touches.push_back({b, std::vector<Byte>(n), {}, std::vector<double>(n)});
                    }
                    auto& touch = group.touches[occ[b]];
                    if (edge_index[d] < 0) {
                        edge_index[d] = int(edges.size());
                        rows[d].push_back(edge_index[d]);
                        edges.push_back({j, d, std::vector<Byte>(n)});
                        touch.edges.push_back(edge_index[d]);
                    }
                    edges[edge_index[d]].toggle[a] = 1;
                    touch.toggle[a] |= Byte(1 << bit[d]);
                }
            }
            for (auto& t : group.touches) {
                occ[t.block] = -1;
                for (int e : t.edges) edge_index[edges[e].check] = -1;
                for (const auto& u : group.touches)
                    for (int e : u.edges) blocks[t.block].neighborhood.push_back(edges[e].check);
            }
        }
        for (auto& b : blocks) {
            auto& r = b.neighborhood;
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
    }

    // Keep each block's best local BP snapshot. The guide tilts an outcome's
    // log odds against the group's most probable outcome by the messages
    // from outside the block.
    void update_bank(const std::vector<Byte>& unsat, int rw) {
        for (auto& b : blocks) {
            if (!b.local && rw) continue;
            int local = 0;
            for (int d : b.neighborhood) local += unsat[d];
            if (local > b.local || (local == b.local && rw > b.global)) continue;
            double cost = 0;
            for (auto [j, k] : b.occurrences) {
                const auto& g = groups[j];
                cost -= g.choices[g.decision].logp;
            }
            if (local == b.local && rw == b.global && cost >= b.cost - 1e-4) continue;
            b.local = local;
            b.global = rw;
            b.cost = cost;
            const double clip = rw ? 8 : 12;
            for (auto [j, k] : b.occurrences) {
                auto& g = groups[j];
                auto& t = g.touches[k];
                for (int a = 0; a < int(g.choices.size()); ++a) {
                    if (!g.choices[a].p) continue;
                    const int r = g.reference;
                    double x = (g.post[a] - g.choices[a].logp) - (g.post[r] - g.choices[r].logp);
                    for (int e : t.edges) {
                        const auto& edge = edges[e];
                        x -= edge.message * (int(edge.toggle[a]) - int(edge.toggle[r]));
                    }
                    t.external[a] = std::clamp(x, -clip, clip);
                }
            }
        }
    }

    // A group has one edge per check. Marginalize its outcomes over even and
    // odd effect on that check, without the check's own incoming message.
    double bias(const Edge& e) const {
        const auto& logp = groups[e.group].post;
        double peak = -INFINITY;
        for (int a = 0; a < int(logp.size()); ++a)
            peak = std::max(peak, logp[a] - e.message * e.toggle[a]);
        double z[2]{};
        for (int a = 0; a < int(logp.size()); ++a)
            z[e.toggle[a]] += std::exp(logp[a] - e.message * e.toggle[a] - peak);
        return (z[0] - z[1]) / (z[0] + z[1]);
    }

    void apply(Edge& e) {
        auto& logp = groups[e.group].post;
        for (int a = 0; a < int(logp.size()); ++a)
            if (e.toggle[a]) logp[a] += e.pending - e.message;
        e.message = e.pending;
    }

    // Guide: check-serial BP, 24 rounds, damping 0.85 (as the binary audit).
    // Ranking: 16 synchronous rounds, damping 0.65, score = log odds of the
    // null outcome against any listed outcome (as the binary region ranking).
    std::vector<double> bp(bool ranking) {
        auto unsat = syndrome;
        int rw = std::accumulate(unsat.begin(), unsat.end(), 0);
        auto toggle = [&](const Outcome& v) {
            for (int d : v.checks) {
                unsat[d] ^= 1;
                rw += unsat[d] ? 1 : -1;
            }
        };
        auto decide = [&](Group& g) {
            int k = 0;
            for (int a = 1; a < int(g.post.size()); ++a)
                if (g.post[a] >= g.post[k]) k = a;
            if (k != g.decision) {
                toggle(g.choices[g.decision]);
                toggle(g.choices[k]);
                g.decision = k;
            }
        };
        for (auto& g : groups) decide(g);
        if (!ranking && !rw) return {};
        std::vector<double> pre, values, score(groups.size()), low(groups.size(), INFINITY);
        int best = INT_MAX;
        const double rho = ranking ? .65 : .85;
        for (int it = 1; it <= (ranking ? 16 : 24); ++it) {
            for (int d = 0; d < int(rows.size()); ++d) {
                const auto& row = rows[d];
                pre.resize(row.size() + 1);
                values.resize(row.size());
                pre[0] = syndrome[d] ? -1 : 1;
                for (int k = 0; k < int(row.size()); ++k) {
                    values[k] = bias(edges[row[k]]);
                    pre[k + 1] = pre[k] * values[k];
                }
                double tail = 1;
                for (int k = int(row.size()) - 1; k >= 0; --k) {
                    auto& e = edges[row[k]];
                    const double z = std::clamp(pre[k] * tail, -1 + 1e-10, 1 - 1e-10);
                    e.pending = (1 - rho) * e.message - rho * 2 * std::atanh(z);
                    tail *= values[k];
                }
                if (!ranking) {
                    for (int id : row) {
                        apply(edges[id]);
                        decide(groups[edges[id].group]);
                    }
                    if (!rw) {
                        update_bank(unsat, 0);
                        return {};
                    }
                }
            }
            if (!ranking) {
                if (rw < best || (it >= 8 && it % 4 == 0)) update_bank(unsat, rw);
                best = std::min(best, rw);
                continue;
            }
            for (auto& e : edges) apply(e);
            if (it == 2 || it == 4 || it == 8 || it == 12 || it == 16) {
                for (int j = 0; j < int(groups.size()); ++j) {
                    const auto& p = groups[j].post;
                    const double peak = *std::max_element(p.begin() + 1, p.end());
                    double sum = 0;
                    if (std::isfinite(peak))
                        for (int a = 1; a < int(p.size()); ++a) sum += std::exp(p[a] - peak);
                    const double x = p[0] - peak - std::log(sum);
                    low[j] = std::min(low[j], x);
                    if (it > 2) score[j] += x / 4;
                }
            }
        }
        for (int j = 0; j < int(groups.size()); ++j) score[j] = .55 * low[j] + .45 * score[j];
        return score;
    }
};

struct Table {
    int block;
    std::vector<double> change;  // remaining log guide, indexed by pattern * n + outcome
};

// Block suffix tables in reverse traversal order, one XOR convolution per
// group and block. Reachability is tracked separately, so a guide that
// rounds to zero never discards a reachable pattern.
inline std::vector<std::vector<Table>> suffix(const Graph& graph, const std::vector<int>& order) {
    std::vector<std::vector<Table>> tables(graph.groups.size());
    std::vector<Distribution> remaining(graph.blocks.size());
    std::vector<unsigned> reachable(graph.blocks.size(), 1U);
    for (auto& v : remaining) v[0] = 1;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const auto& group = graph.groups[*it];
        const auto& values = group.choices;
        const int n = int(values.size());
        const double ref = values[group.reference].logp;
        for (const auto& t : group.touches) {
            const int size = 1 << graph.blocks[t.block].size;
            auto& after = remaining[t.block];
            auto& supported = reachable[t.block];
            unsigned mask = 0;
            Distribution before{};
            std::vector<double> tilted(n);
            double norm = 0;
            for (int a = 0; a < n; ++a)
                if (values[a].p) {
                    // As in the binary guide, the tilt stays inside the box
                    // between the physical odds and their reciprocal.
                    const double odds = values[a].logp - ref;
                    tilted[a] = std::exp(std::clamp(odds + .40 * t.external[a], odds, -odds));
                    norm += tilted[a];
                }
            for (int s = 0; s < size; ++s)
                for (int a = 0; a < n; ++a) {
                    const int next = s ^ t.toggle[a];
                    if (values[a].p && (supported & (1U << next))) {
                        before[s] += after[next] * (tilted[a] / norm);
                        mask |= 1U << s;
                    }
                }
            Distribution log_after{};
            for (int s = 0; s < size; ++s)
                if (supported & (1U << s)) log_after[s] = std::log(std::max(after[s], 1e-300));
            Table table{t.block, std::vector<double>(size * n, -INFINITY)};
            for (int s = 0; s < size; ++s)
                if (mask & (1U << s)) {
                    const double prev = std::log(std::max(before[s], 1e-300));
                    for (int a = 0; a < n; ++a) {
                        const int next = s ^ t.toggle[a];
                        if (values[a].p && (supported & (1U << next)))
                            table.change[s * n + a] = log_after[next] - prev;
                    }
                }
            tables[*it].push_back(std::move(table));
            after = before;
            supported = mask;
        }
    }
    return tables;
}

struct Trace {
    std::vector<long double> mass;
    std::vector<std::vector<int>> reps;
    long double scale = 0;
    int tag = -1;
    Word transitions = 0;
    explicit Trace(int bits) : mass(1 << bits), reps(1 << bits) {}
};

struct Node {
    Id parent;
    std::int32_t col;
};

struct State {
    long double mass = 0;
    Word hash = 0;
    double guide = 0, witness = -INFINITY;
    Id parent = 0;
    int column = -1, frame = 0;
};

// One sweep. Keys pack each block's residual pattern in 4 bits. Children
// with equal residual and frame merge; their masses are disjoint path sets.
// Pruning uses the binary audit's routine; the sampled path is tracked
// passively and never enters a score or a tie break.
inline Trace sweep(const Graph& graph, const std::vector<int>& order, const Byte* path,
                   int width, double delta, bool witnesses) {
    Trace out(graph.bits);
    const auto tables = suffix(graph, order);
    const int words = (int(graph.blocks.size()) + 15) / 16;
    std::vector<Word> keys(words), children;
    for (int d = 0; d < int(graph.syndrome.size()); ++d)
        if (graph.syndrome[d]) {
            if (graph.rows[d].empty()) return out;  // no outcome can explain it
            const int block = graph.block_id[d];
            keys[block / 16] |= Word(1) << (4 * (block % 16) + graph.bit[d]);
        }
    std::vector<State> current(1), merged;
    current[0].mass = 1;
    current[0].witness = 0;
    std::vector<Node> arena(1);
    gf_v2::WitnessPaths<Node> paths(arena);
    std::vector<Id> roots(1), table, survivors, critical;
    std::vector<Byte> bins;
    std::vector<double> scores, adjustments;
    std::vector<Word> toggles;
    constexpr Id absent = std::numeric_limits<Id>::max();
    Id tracked = path ? 0 : absent;
    for (int j : order) {
        const auto& g = graph.groups[j];
        const int n = int(g.choices.size());
        if (witnesses) paths.compact_if_needed(roots);
        const std::size_t count = n * current.size();
        if (count >= absent) throw std::overflow_error("Too many exclusive transitions");
        toggles.assign(n * words, 0);
        for (const auto& t : g.touches)
            for (int a = 0; a < n; ++a)
                toggles[a * words + t.block / 16] |= Word(t.toggle[a]) << (4 * (t.block % 16));
        out.transitions += count;
        std::size_t slots = 2;
        while (slots < 2 * count) slots *= 2;
        table.assign(slots, absent);
        children.resize(count * words);
        merged.clear();
        merged.reserve(count);
        adjustments.resize(n);
        Id marked = absent;
        for (Id u = 0; u < current.size(); ++u) {
            const auto& parent = current[u];
            const Word* key = keys.data() + std::size_t(u) * words;
            std::fill(adjustments.begin(), adjustments.end(), parent.guide);
            for (const auto& t : tables[j]) {
                const int pat = (key[t.block / 16] >> (4 * (t.block % 16))) & 15;
                const double* inc = t.change.data() + pat * n;
                for (int a = 0; a < n; ++a) adjustments[a] += inc[a];
            }
            for (int a = 0; a < n; ++a) {
                const auto& v = g.choices[a];
                if (!std::isfinite(adjustments[a]) || !v.p) continue;
                const Word hash = parent.hash ^ v.hash;
                const int frame = parent.frame ^ v.frame;
                const Word* dx = toggles.data() + a * words;
                std::size_t slot = hash & (slots - 1);
                for (; table[slot] != absent; slot = (slot + 1) & (slots - 1)) {
                    const Id id = table[slot];
                    if (merged[id].hash != hash || merged[id].frame != frame) continue;
                    const auto* child = children.data() + std::size_t(id) * words;
                    int w = 0;
                    while (w < words && child[w] == (key[w] ^ dx[w])) ++w;
                    if (w == words) break;
                }
                Id& id = table[slot];
                if (id == absent) {
                    id = static_cast<Id>(merged.size());
                    merged.emplace_back();
                    auto& m = merged.back();
                    m.hash = hash;
                    m.frame = frame;
                    m.guide = adjustments[a];
                    auto* child = children.data() + std::size_t(id) * words;
                    for (int w = 0; w < words; ++w) child[w] = key[w] ^ dx[w];
                }
                auto& m = merged[id];
                const long double contribution = parent.mass * v.p;
                if (!contribution) throw std::underflow_error("Exclusive path mass underflow");
                m.mass += contribution;
                if (witnesses && parent.witness + v.logp > m.witness) {
                    m.witness = parent.witness + v.logp;
                    m.parent = roots[u];
                    m.column = v.column;
                }
                if (tracked == u && path[j] == a) marked = id;
            }
        }
        if (merged.empty()) return out;
        scores.resize(merged.size());
        double best = -INFINITY;
        for (std::size_t i = 0; i < merged.size(); ++i) {
            const auto& m = merged[i];
            const double lm = m.mass > 1e-290L ? std::log(double(m.mass)) : double(std::log(m.mass));
            scores[i] = lm + m.guide;
            best = std::max(best, scores[i]);
        }
        auto better = [&](Id a, Id b) {
            if (scores[a] != scores[b]) return scores[a] > scores[b];
            if (merged[a].mass != merged[b].mass) return merged[a].mass > merged[b].mass;
            if (merged[a].frame != merged[b].frame) return merged[a].frame < merged[b].frame;
            const Word* x = children.data() + std::size_t(a) * words;
            const Word* y = children.data() + std::size_t(b) * words;
            return std::lexicographical_compare(x, x + words, y, y + words);
        };
        pm3::pm3_prune_scores_histogram_exact(scores.data(), scores.size(), width, best, delta,
                                              survivors, critical, bins, better);
        const auto size = survivors.size();
        current.resize(size);
        keys.resize(words * size);
        if (witnesses) roots.resize(size);
        long double peak = 0;
        tracked = absent;
        for (Id i = 0; i < size; ++i) {
            const Id id = survivors[i];
            const auto& m = merged[id];
            current[i] = m;
            std::copy_n(children.data() + std::size_t(id) * words, words,
                        keys.data() + std::size_t(i) * words);
            if (id == marked) tracked = i;
            peak = std::max(peak, m.mass);
            if (witnesses) roots[i] = m.column < 0 ? m.parent : paths.append(m.parent, m.column);
        }
        if (peak < 1e-100L) {
            for (auto& v : current) v.mass /= peak;
            out.scale += std::log(peak);
        }
    }
    // Every surviving state has an empty residual: the suffix tables admit
    // only patterns the remaining groups can still clear.
    for (Id i = 0; i < current.size(); ++i) {
        const int y = current[i].frame;
        out.mass[y] = current[i].mass;
        if (i == tracked) out.tag = y;
        if (witnesses)
            for (Id node = roots[i]; node; node = arena[node].parent)
                out.reps[y].push_back(arena[node].col);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Python binding: exclusive_trace(bits, groups, blocks, orders, syndrome,
// path or None, width, delta, rank, witnesses)
// groups: tuple of tuples of (p, detector tuple, frame); outcome 0 is null.
// ---------------------------------------------------------------------------
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid exclusive audit input");
}

inline int py_index(PyObject* item, int limit) {
    const long v = PyLong_AsLong(item);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        require(false);
    }
    require(v >= 0 && v < limit);
    return int(v);
}

inline int py_count(PyObject* tuple) {
    require(PyTuple_Check(tuple));
    const auto n = PyTuple_GET_SIZE(tuple);
    require(n > 0 && n < INT_MAX);
    return int(n);
}

inline Graph parse(int bits, PyObject* groups, PyObject* blocks, PyObject* orders,
                   PyObject* syndrome, PyObject* path) {
    Graph graph;
    graph.bits = bits;
    const int m = py_count(blocks), n = py_count(groups);
    require(bits >= 1 && bits <= 12 && py_count(orders) == 2);
    require(PyBytes_Check(syndrome) && PyBytes_GET_SIZE(syndrome) == m);
    const auto* s = reinterpret_cast<const Byte*>(PyBytes_AS_STRING(syndrome));
    graph.syndrome.assign(s, s + m);
    graph.rows.resize(m);
    graph.blocks.resize(m);
    int nb = 0;
    for (int i = 0; i < m; ++i) {
        const int b = py_index(PyTuple_GET_ITEM(blocks, i), m);
        graph.block_id.push_back(b);
        graph.bit.push_back(graph.blocks[b].size++);
        require(graph.bit.back() < 4 && s[i] <= 1);
        nb = std::max(nb, b + 1);
    }
    graph.blocks.resize(nb);
    for (int dir = 0; dir < 2; ++dir) {
        auto* ids = PyTuple_GET_ITEM(orders, dir);
        require(py_count(ids) == n);
        std::vector<Byte> seen(n);
        for (int j = 0; j < n; ++j) {
            const int g = py_index(PyTuple_GET_ITEM(ids, j), n);
            require(!seen[g]);
            seen[g] = 1;
            graph.order[dir].push_back(g);
        }
    }
    require(path == Py_None || (PyBytes_Check(path) && PyBytes_GET_SIZE(path) == n));
    graph.groups.resize(n);
    int column = 0;
    for (int j = 0; j < n; ++j) {
        auto* group = PyTuple_GET_ITEM(groups, j);
        const int degree = py_count(group);
        require(degree >= 2 && degree <= 256 && column < INT_MAX - degree);
        double total = 0;
        for (int a = 0; a < degree; ++a) {
            auto* item = PyTuple_GET_ITEM(group, a);
            require(py_count(item) == 3);
            const double p = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 0));
            require(!PyErr_Occurred());
            auto* rows = PyTuple_GET_ITEM(item, 1);
            const int label = py_index(PyTuple_GET_ITEM(item, 2), 1 << bits);
            require(p >= 0 && p <= 1 && PyTuple_Check(rows));
            Outcome v{p, p == 0 ? -INFINITY : std::log(p), label, a ? column++ : -1, 0, {}};
            for (int l = 0; l < bits; ++l)
                if ((label >> l) & 1) v.hash ^= token(l);
            for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(rows); ++k) {
                const int d = py_index(PyTuple_GET_ITEM(rows, k), m);
                require(v.checks.empty() || d > v.checks.back());
                v.checks.push_back(d);
                v.hash ^= token(d + bits);
            }
            require(a || (v.checks.empty() && label == 0));
            require(!a || p > 0);
            total += p;
            graph.groups[j].choices.push_back(std::move(v));
        }
        require(std::abs(total - 1) < 1e-12);
        if (path != Py_None) {
            const Byte a = static_cast<Byte>(PyBytes_AS_STRING(path)[j]);
            require(a < degree && graph.groups[j].choices[a].p > 0);
        }
    }
    graph.prepare();
    return graph;
}

inline PyObject* py_exclusive_trace(PyObject*, PyObject* args) {
    PyObject *groups, *blocks, *orders, *syndrome, *path;
    int bits, width, rank, witness;
    double delta;
    if (!PyArg_ParseTuple(args, "iOOOOOidpp", &bits, &groups, &blocks, &orders, &syndrome, &path,
                          &width, &delta, &rank, &witness))
        return nullptr;
    try {
        require(width > 0 && width <= 131072 && delta >= 0 && std::isfinite(delta));
        auto graph = parse(bits, groups, blocks, orders, syndrome, path);
        const Byte* x = path == Py_None ? nullptr : reinterpret_cast<const Byte*>(PyBytes_AS_STRING(path));
        std::vector<double> scores;
        std::vector<Trace> results;
        std::exception_ptr error;
        Py_BEGIN_ALLOW_THREADS
        try {
            scores = graph.bp(rank);
            if (!rank)
                for (const auto& order : graph.order)
                    results.push_back(sweep(graph, order, x, width, delta, witness));
        } catch (...) {
            error = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (error) std::rethrow_exception(error);
        if (rank)
            return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(scores.data()),
                                             Py_ssize_t(scores.size() * sizeof(double)));
        // Both directions share one normalizer; an empty sweep cannot set it.
        long double peak = -INFINITY;
        for (const auto& r : results)
            for (auto mass : r.mass)
                if (mass > 0) peak = std::max(peak, r.scale + std::log(mass));
        if (!std::isfinite(peak)) peak = 0;
        const int n = 1 << bits;
        std::vector<double> mass(2 * n);
        for (int i = 0; i < 2; ++i) {
            const auto& r = results[i];
            for (int y = 0; y < n; ++y)
                if (r.mass[y]) mass[i * n + y] = double(std::exp(std::log(r.mass[y]) + r.scale - peak));
        }
        PyObject* reps = PyDict_New();
        if (!reps) return nullptr;
        if (witness)
            for (int y = 0; y < n; ++y) {
                if (!mass[y] && !mass[n + y]) continue;
                const auto& cols = results[mass[n + y] > mass[y]].reps[y];
                PyObject* key = PyLong_FromLong(y);
                PyObject* val = PyBytes_FromStringAndSize(reinterpret_cast<const char*>(cols.data()),
                                                          Py_ssize_t(cols.size() * sizeof(int)));
                if (!key || !val || PyDict_SetItem(reps, key, val) < 0) {
                    Py_XDECREF(key);
                    Py_XDECREF(val);
                    Py_DECREF(reps);
                    return nullptr;
                }
                Py_DECREF(key);
                Py_DECREF(val);
            }
        return Py_BuildValue("y#(ii)dKN", reinterpret_cast<const char*>(mass.data()),
                             Py_ssize_t(mass.size() * sizeof(double)), results[0].tag, results[1].tag,
                             double(peak),
                             static_cast<unsigned long long>(results[0].transitions + results[1].transitions),
                             reps);
    } catch (const std::exception& ex) {
        PyErr_SetString(PyExc_ValueError, ex.what());
        return nullptr;
    }
}

}  // namespace exclusive
