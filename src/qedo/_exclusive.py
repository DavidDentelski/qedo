# SPDX-License-Identifier: AGPL-3.0-only
"""Mutually exclusive outcomes: Stim channels compiled to independent groups, and their audit.

A group is one location where at most one outcome occurs: one target of a Pauli or
depolarizing channel, or one E/ELSE_CORRELATED_ERROR chain. All other noise comes from
Stim's strict detector error model, one group per fault. Within a group, outcomes with
the same detector and logical effect are combined and outcomes without effect are folded
into "no event"; this changes neither syndromes, truths nor the optimal error rate.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import batched, product

import numpy as np
import stim
from scipy.sparse import csc_matrix, csr_matrix

from . import _engine as eng
from ._gf import _native
from ._gf.spec import _select_best_column_order, build_kikuchi_blocks
from ._model import Model

CHANNELS = ("PAULI_CHANNEL_1", "PAULI_CHANNEL_2", "DEPOLARIZE1", "DEPOLARIZE2")
PAULIS = (None, stim.target_x, stim.target_y, stim.target_z)


def _fraction(x):
    # Stim stores doubles. Their shortest decimal text is the intended probability.
    p = Fraction(repr(float(x)))
    if not 0 <= p <= 1:
        raise ValueError("Noise probabilities must lie in [0, 1].")
    return p


def _effects(event, n):
    ds, ls, markers = set(), set(), set()
    for t in event.targets_copy():
        if t.is_relative_detector_id():
            (ds if t.val < n else markers).symmetric_difference_update([t.val])
        elif t.is_logical_observable_id():
            ls.symmetric_difference_update([t.val])
        elif not t.is_separator():
            raise ValueError("Unsupported fault target.")
    return ds, ls, sorted(m - n for m in markers)


def compile_groups(circuit):
    """Return independent groups, each a list of (probability, detectors, observables)."""
    # Every outcome gets its own fresh marker qubit and detector in a probe copy, so Stim
    # itself propagates each outcome. Probe probabilities never enter the model.
    probe, branches, chains = stim.Circuit(), [], []
    base = circuit.num_qubits

    def add(p, targets):
        marker = stim.target_x(base + len(branches))
        probe.append("E", [*targets, marker], 0.25)
        chains[-1].append(len(branches))
        branches.append(p)

    remaining = None
    for op in circuit.flattened():
        name = op.name
        if name == "ELSE_CORRELATED_ERROR":
            if remaining is None:
                raise ValueError("ELSE_CORRELATED_ERROR must follow E or another ELSE_CORRELATED_ERROR.")
            p = _fraction(op.gate_args_copy()[0])
            add(remaining * p, op.targets_copy())
            remaining *= 1 - p
            continue
        remaining = None
        if name == "E":
            chains.append([])
            p = _fraction(op.gate_args_copy()[0])
            add(p, op.targets_copy())
            remaining = 1 - p
        elif name in CHANNELS:
            size = int(name[-1])
            args = [_fraction(a) for a in op.gate_args_copy()]
            if name.startswith("DEPOLARIZE"):
                args = [args[0] / (4**size - 1)] * (4**size - 1)
            if sum(args) > 1:
                raise ValueError(f"{name} probabilities sum to more than one.")
            for qubits in batched(op.targets_copy(), size):
                chains.append([])
                paulis = product(PAULIS, repeat=size)
                next(paulis)  # identity: the residual probability
                for p, ops in zip(args, paulis, strict=True):
                    add(p, [f(q.value) for f, q in zip(ops, qubits) if f])
        else:
            probe.append(op)
    if branches:
        probe.append("M", range(base, base + len(branches)))
        for i in range(len(branches)):
            probe.append("DETECTOR", [stim.target_rec(i - len(branches))])
    try:
        dem = probe.detector_error_model()
    except ValueError as exc:
        raise ValueError(f"Exclusive mode cannot compile the remaining noise: {exc}") from exc
    n = circuit.num_detectors
    effects, background = {}, []
    for event in dem.flattened():
        if event.type != "error":
            continue
        ds, ls, markers = _effects(event, n)
        (p,) = event.args_copy()
        if not markers:
            if p and (ds or ls):
                background.append([(_fraction(p), ds, ls)])
            continue
        if len(markers) != 1 or markers[0] in effects or p != 0.25:
            raise ValueError("Ambiguous outcome probe.")
        effects[markers[0]] = (ds, ls)
    if set(effects) != set(range(len(branches))):
        raise ValueError("Incomplete outcome probes.")
    groups = []
    for chain in chains:
        combined = {}
        for i in chain:
            ds, ls = effects[i]
            key = (tuple(sorted(ds)), tuple(sorted(ls)))
            if branches[i] and key != ((), ()):
                combined[key] = combined.get(key, 0) + branches[i]
        if combined:
            groups.append([(p, set(ds), set(ls)) for (ds, ls), p in combined.items()])
    return background + groups


def _matrix(columns, n):
    ends = np.cumsum([0] + [len(rows) for rows in columns])
    rows = [i for col in columns for i in col]
    return csc_matrix((np.ones(len(rows), np.int32), rows, ends), shape=(n, len(columns)))


class Plan:
    """Native inputs for one set of groups: outcomes, detector blocks and both orders."""

    def __init__(self, groups, detectors, bits):
        self.groups = groups
        self.bits = bits
        cols = [ds for g in groups for _, ds, _ in g[1:]]
        p = np.array([q for g in groups for q, _, _ in g[1:]])
        blocks = build_kikuchi_blocks(_matrix(cols, detectors), p, max_block_size=4)
        support = [tuple(sorted({d for _, ds, _ in g for d in ds})) for g in groups]
        adjacency = _matrix(support, detectors)
        orders = tuple(
            tuple(_select_best_column_order(adjacency, support, detectors, reverse=r))
            for r in (False, True)
        )
        self.args = (bits, groups, tuple(blocks.tolist()), orders)

    def trace(self, s, path, width, delta=16.0, witnesses=False):
        record = None if path is None else bytes(path)
        buf, tags, scale, steps, reps = _native.exclusive_trace(
            *self.args, bytes(s), record, width, delta, False, witnesses
        )
        mass = np.frombuffer(buf, np.float64).reshape(2, 1 << self.bits).copy()
        assert np.isfinite(mass).all() and (mass >= 0).all()
        reps = {y: np.frombuffer(c, dtype=np.int32) for y, c in reps.items()}
        return mass, np.asarray(tags), scale, steps, reps

    def rank(self, s):
        buf = _native.exclusive_trace(*self.args, bytes(s), None, 1, 0.0, True, False)
        return np.argsort(np.frombuffer(buf, np.float64), kind="stable")


class ExclusiveModel(Model):
    """The same evaluator interface as Model, with one column per listed outcome.

    Columns: background faults first in Stim's order, then each group's outcomes in
    circuit order. A valid path uses at most one column per group.
    """

    def __init__(self, text):
        if not __debug__:
            raise RuntimeError("Run with assertions enabled.")
        self.c = stim.Circuit(text)
        if not self.c.num_detectors or not 1 <= self.c.num_observables <= 12:
            raise ValueError("The circuit needs detectors and 1 to 12 logical observables.")
        self.bits = self.c.num_observables
        self.groups = compile_groups(self.c)
        if not self.groups:
            raise ValueError("The circuit has no stochastic faults.")
        if max(map(len, self.groups)) > 255:
            raise ValueError("A group may list at most 255 outcomes with distinct effects.")
        detectors = self.c.num_detectors
        native = []
        for g in self.groups:
            null = float(1 - sum(p for p, _, _ in g))
            native.append(
                ((null, (), 0),)
                + tuple((float(p), tuple(sorted(ds)), sum(1 << i for i in ls)) for p, ds, ls in g)
            )
        self.plan = Plan(tuple(native), detectors, self.bits)
        self.D = _matrix([ds for g in self.groups for _, ds, _ in g], detectors)
        self.L = _matrix([ls for g in self.groups for _, _, ls in g], self.bits)
        self.p = np.array([float(p) for g in self.groups for p, _, _ in g])
        sizes = np.array([len(g) for g in self.groups])
        self.starts = np.r_[0, np.cumsum(sizes)]
        self.owner = np.repeat(np.arange(len(sizes)), sizes)
        q = np.array([float(sum(p for p, _, _ in g)) for g in self.groups])
        self.certain = np.flatnonzero(q >= 1.0)  # a listed outcome occurs on every draw
        self.random = np.flatnonzero(q < 1.0)
        self.intensity = np.cumsum(-np.log1p(-q[self.random]))
        # Per column: group index + cumulative conditional probability within the group.
        cond = self.p / q[self.owner]
        within = np.concatenate([np.cumsum(cond[a:b]) for a, b in zip(self.starts, self.starts[1:])])
        self.cumulative = self.owner + within
        self.strides = 1 << np.arange(self.bits)
        self.index = None
        self.matching = None
        self.clients = {}

    def _matching_dem(self):
        # Only the prediction approximates. The audit uses the exact groups.
        return self.c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)

    def sample(self, n, rng):
        # A group fires with probability q via a Poisson arrival on its intensity,
        # then picks an outcome with its conditional probabilities.
        lam = self.intensity
        if len(lam):
            cnt = rng.poisson(lam[-1], n)
            hit = self.random[np.searchsorted(lam, rng.random(cnt.sum()) * lam[-1])]
            rows = np.repeat(np.arange(n), cnt)
        else:
            hit = rows = np.zeros(0, np.int64)
        rows = np.r_[rows, np.repeat(np.arange(n), len(self.certain))]
        hit = np.r_[hit, np.tile(self.certain, n)]
        pairs = np.unique(rows.astype(np.int64) * len(self.groups) + hit)
        rows, hit = pairs // len(self.groups), pairs % len(self.groups)
        col = np.searchsorted(self.cumulative, hit + rng.random(len(hit)), side="right")
        col = np.clip(col, self.starts[hit], self.starts[hit + 1] - 1)
        counts = np.bincount(rows, minlength=n)
        return csr_matrix(
            (np.ones(len(col), np.int32), col, np.r_[0, np.cumsum(counts)]),
            shape=(n, len(self.p)),
        )

    def check(self, e):
        """Reject impossible paths: two outcomes of one group, or a certain group left out."""
        a = csr_matrix(e)
        a.sum_duplicates()
        if np.any(a.data != 1):
            raise ValueError("Exclusive fault columns must be zero or one.")
        rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
        keys = rows * len(self.groups) + self.owner[a.indices]
        if len(np.unique(keys)) != len(keys):
            raise ValueError("A path uses two mutually exclusive outcomes.")
        if len(self.certain):
            present = np.zeros((a.shape[0], len(self.groups)), bool)
            present[rows, self.owner[a.indices]] = True
            if not present[:, self.certain].all():
                raise ValueError("A path misses a group whose outcomes are certain.")

    def project(self, e):
        self.check(e)
        return super().project(e)

    def _expand(self, seed):
        # Signatures may repeat across groups. Take every group with a matching
        # signature, and never split a group's outcomes across a region.
        if self.index is None:
            self.index = eng.lookup(self.D, self.L, unique=False)
            self.equivalent = defaultdict(set)
            for col, sig in enumerate(self.index[0]):
                self.equivalent[sig].add(int(self.owner[col]))
        return {g for j in eng.expand(seed, *self.index) for g in self.equivalent[self.index[0][j]]}

    def _regions(self, s, path, y, payer, reps):
        for label in (y, payer):
            if label in reps:
                cols = reps[label]
                assert len(np.unique(self.owner[cols])) == len(cols)
                eng.check(self.D, self.L, eng.vector(cols, len(self.p)), s, label)
        a, b = set(reps.get(y, ())), set(reps.get(payer, ()))
        ranking = self.plan.rank(s)
        switch = self._expand(a ^ b)
        for mode, n, width in eng.MENU:
            seed = switch if mode == "switch" else self._expand(a | b)
            ids = sorted(seed | set(ranking[:n].tolist()))
            groups = tuple(self.plan.groups[j] for j in ids)
            # Condition on the whole outside assignment; inside, the groups keep
            # their own laws and the outside adds a common offset to both frames.
            sub = self.plan if len(ids) == len(self.plan.groups) else Plan(groups, len(s), self.bits)
            # The inside choices of the sampled path give the region's syndrome and frame.
            choices = path[ids]
            inside = np.zeros_like(s)
            yz = 0
            for g, j in zip(groups, choices, strict=True):
                _, ds, frame = g[j]
                inside[list(ds)] ^= 1
                yz ^= frame
            kz = yz ^ y ^ payer
            mass, tags, _, _, _ = sub.trace(inside, choices, width, 18.0)
            assert np.all((tags < 0) | (tags == yz))
            yield dict(
                class_k=float(mass[:, kz].max()),
                af=float(mass[0, yz]),
                ar=float(mass[1, yz]),
                tf=int(tags[0] == yz),
                tr=int(tags[1] == yz),
            )

    def marks(self, s, e, y, u, g, width, fast, skip=None):
        mask = g != y
        if skip is not None:
            mask &= ~skip
        out = np.zeros((len(y), 3), np.uint8)
        for i in np.flatnonzero(mask):
            cols = e[i].indices if hasattr(e, "indptr") else np.flatnonzero(e[i])
            path = np.zeros(len(self.groups), np.uint8)
            owners = self.owner[cols]
            path[owners] = cols - self.starts[owners] + 1
            truth, guess = int(y[i]), int(g[i])
            M, T, _, _, reps = self.plan.trace(s[i], path, width, witnesses=True)
            out[i] = eng.allocate(
                M, T, truth, guess, float(u[i]), fast,
                lambda payer, use: self._regions(s[i], path, truth, payer, reps if use else {}),
            )
        return out
