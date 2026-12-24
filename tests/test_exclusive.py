# SPDX-License-Identifier: AGPL-3.0-only
"""Mutually exclusive outcomes (exclusive=True)."""

import itertools
import json
from fractions import Fraction

import numpy as np
import pytest
import stim

import qedo as qa
from qedo import _engine as eng
from qedo._exclusive import ExclusiveModel, compile_groups
from qedo._model import Model

ALL = """
R 0 1 2 3
DEPOLARIZE1(0.05) 0
PAULI_CHANNEL_1(0.02, 0.01, 0.04) 1
DEPOLARIZE2(0.06) 2 3
CX 0 1 2 3
PAULI_CHANNEL_2(0.01, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.011, 0.012, 0.013, 0.014, 0.015) 1 2
E(0.03) X0 X3
ELSE_CORRELATED_ERROR(0.1) Z1 X2
ELSE_CORRELATED_ERROR(0.2) Y3
X_ERROR(0.02) 0
M(0.01) 0 1 2 3
DETECTOR rec[-4] rec[-3]
DETECTOR rec[-3] rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-4]
OBSERVABLE_INCLUDE(1) rec[-1]
"""


def pauli_circuit():
    return stim.Circuit(ALL)


def surface_code_capacity(px, py, pz, noisy=range(9), extra=""):
    """Rotated d=3 code with perfect stabilizer readout before and after one round of noise.

    Qubit 9 is a noiseless reference sharing a logical Bell pair with the code, so the X and
    Z logical checks commute and both frames are deterministic.
    """
    # Qubits 0-8 row by row. Every X check overlaps every Z check on an even set.
    X = [[1, 2, 4, 5], [3, 4, 6, 7], [0, 1], [7, 8]]
    Z = [[0, 1, 3, 4], [4, 5, 7, 8], [2, 5], [3, 6]]
    stabs = [("X", q) for q in X] + [("Z", q) for q in Z]
    logicals = [("X", [0, 3, 6]), ("Z", [0, 1, 2])]
    checks = stabs + [(k, q + [9]) for k, q in logicals]

    def mpp():
        return "MPP " + " ".join("*".join(f"{k}{q}" for q in qs) for k, qs in checks)

    lines = [mpp(), f"PAULI_CHANNEL_1({px}, {py}, {pz}) " + " ".join(map(str, noisy)), extra, mpp()]
    n = len(checks)
    for i in range(len(stabs)):
        lines.append(f"DETECTOR rec[{i - n}] rec[{i - 2 * n}]")
    for k in range(2):
        i = len(stabs) + k
        lines.append(f"OBSERVABLE_INCLUDE({k}) rec[{i - n}] rec[{i - 2 * n}]")
    return stim.Circuit("\n".join(lines)), stabs, logicals


def exact_distribution(model):
    """Exact law of (syndrome, frame) from the groups, by enumeration with fractions."""
    law = {(0, 0): Fraction(1)}
    for g in model.groups:
        null = 1 - sum(p for p, _, _ in g)
        out = {}
        for (s, y), w in law.items():
            out[(s, y)] = out.get((s, y), 0) + w * null
            for p, ds, ls in g:
                key = (s ^ sum(1 << d for d in ds), y ^ sum(1 << i for i in ls))
                out[key] = out.get(key, 0) + w * p
        law = out
    return law


def stim_counts(c, shots, seed):
    det, obs = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    s = det.astype(np.int64) @ (1 << np.arange(det.shape[1]))
    y = obs.astype(np.int64) @ (1 << np.arange(obs.shape[1]))
    keys, n = np.unique(np.stack([s, y], 1), axis=0, return_counts=True)
    return {(int(a), int(b)): int(k) for (a, b), k in zip(keys, n)}


def assert_matches(law, counts, shots):
    # Every cell within 5 standard deviations, and nothing outside the support.
    for key, k in counts.items():
        assert key in law, key
    for key, q in law.items():
        q = float(q)
        k = counts.get(key, 0)
        assert abs(k - shots * q) <= 5 * np.sqrt(shots * q * (1 - q)) + 3, (key, k, shots * q)


def test_groups_follow_stim():
    c = pauli_circuit()
    m = ExclusiveModel(str(c))
    # Stim's own sampler draws every channel exactly, including PAULI_CHANNEL_2 and ELSE.
    shots = 400_000
    assert_matches(exact_distribution(m), stim_counts(c, shots, 3), shots)
    # The probability arithmetic of an ELSE chain is exact: p, (1-p)q, (1-p)(1-q)r.
    chain = stim.Circuit(
        "R 0 1\nE(0.1) X0\nELSE_CORRELATED_ERROR(0.2) X1\nELSE_CORRELATED_ERROR(0.5) X0 X1\n"
        "M 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    (g,) = compile_groups(chain)
    assert sorted(p for p, _, _ in g) == [Fraction(1, 10), Fraction(9, 50), Fraction(9, 25)]


def test_binary_law_where_stim_is_exact():
    # Without PAULI_CHANNEL_2 or ELSE, Stim's strict model is exact, and both laws agree.
    text = "\n".join(
        line for line in ALL.splitlines() if not line.startswith(("PAULI_CHANNEL_2", "E", "ELSE"))
    )
    binary, grouped = Model(text), ExclusiveModel(text)
    law = exact_distribution(grouped)
    ref = {(0, 0): 1.0}
    for j, p in enumerate(binary.p):
        d = sum(1 << int(i) for i in binary.D[:, [j]].indices)
        l = sum(1 << int(i) for i in binary.L[:, [j]].indices)
        out = {}
        for (s, y), w in ref.items():
            out[(s, y)] = out.get((s, y), 0) + w * (1 - p)
            out[(s ^ d, y ^ l)] = out.get((s ^ d, y ^ l), 0) + w * p
        ref = out
    assert set(law) == {k for k, v in ref.items() if v > 1e-18}
    for k, v in law.items():
        assert abs(float(v) - ref[k]) < 1e-14


def test_sampler():
    m = ExclusiveModel(ALL)
    shots = 400_000
    e = m.sample(shots, np.random.default_rng(1))
    s, y = m.project(e)  # also checks one outcome per group
    sv = s.astype(np.int64) @ (1 << np.arange(s.shape[1]))
    keys, n = np.unique(np.stack([sv, y.astype(np.int64)], 1), axis=0, return_counts=True)
    assert_matches(exact_distribution(m), {(int(a), int(b)): int(k) for (a, b), k in zip(keys, n)}, shots)
    # X and Y have one effect before a Z measurement: combined, they occur on every draw.
    sure = ExclusiveModel("R 0\nPAULI_CHANNEL_1(0.5, 0.5, 0) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert sure.groups == [[(Fraction(1), {0}, {0})]]
    assert sure.sample(1000, np.random.default_rng(2)).getnnz(axis=1).min() == 1
    with pytest.raises(ValueError, match="certain"):
        sure.project(np.zeros((1, 1), np.uint8))


def all_paths(m):
    """Every path with its exact probability, as (choice per group, probability)."""
    options = [[(0, 1 - sum(p for p, _, _ in g))] + [(a + 1, p) for a, (p, _, _) in enumerate(g)] for g in m.groups]
    for combo in itertools.product(*options):
        prob = Fraction(1)
        for _, p in combo:
            prob *= p
        if prob:
            yield np.array([a for a, _ in combo], np.uint8), prob


def columns(m, path):
    ids = np.flatnonzero(path)
    return m.starts[ids] + path[ids] - 1


def small():
    # Five Pauli groups of three outcomes, a three-outcome ELSE chain and two single
    # faults: 4**5 * 4 * 4 = 16,384 paths, 8 detectors and 2 logical bits.
    extra = "E(0.04) X5 Z6\nELSE_CORRELATED_ERROR(0.2) Y7\nELSE_CORRELATED_ERROR(0.1) Z5 Z8\nX_ERROR(0.05) 6 8"
    c, _, _ = surface_code_capacity(0.04, 0.05, 0.07, noisy=range(5), extra=extra)
    return ExclusiveModel(str(c))


def class_masses(m):
    q = {}
    for path, prob in all_paths(m):
        e = eng.vector(columns(m, path), len(m.p))
        s, y = m.project(e[None])
        key = bytes(s[0])
        q.setdefault(key, np.zeros(1 << m.bits))
        q[key][int(y[0])] += float(prob)
    return q


@pytest.mark.parametrize("width, delta", [(8192, 120.0), (2, 4.0)])
def test_retained_mass_and_passive_tags(width, delta):
    m = small()
    exact = class_masses(m)
    retained = {}
    for path, prob in all_paths(m):
        e = eng.vector(columns(m, path), len(m.p))
        s, y = m.project(e[None])
        M, T, scale, _, _ = m.plan.trace(s[0], path, width, delta)
        a = M * np.exp(scale)
        q = exact[bytes(s[0])]
        assert np.all(a <= q * (1 + 1e-10) + 1e-17)
        assert np.all((T == y[0]) | (T == -1))
        if width == 8192:
            assert np.allclose(a, q, rtol=1e-11, atol=1e-17)
            assert np.all(T == y[0])
        # Tagged paths add up to exactly the retained mass of each sweep.
        r = retained.setdefault(bytes(s[0]), [a, np.zeros_like(a)])
        for d in range(2):
            if T[d] >= 0:
                r[1][d, T[d]] += float(prob)
    for a, tagged in retained.values():
        assert np.allclose(tagged, a, rtol=1e-10, atol=1e-17)


def mark_probability(m, s, path, y, g, width, fast, steps):
    """Bounds on the marking probability of one failure, by bisection on the uniform."""
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        u = (lo + hi) / 2
        e = eng.vector(columns(m, path), len(m.p))[None]
        marked = m.marks(s[None], e, np.array([y]), np.array([u]), np.array([g], np.uint16), width, fast)[0, 1]
        lo, hi = (u, hi) if marked else (lo, u)
    return lo, hi


@pytest.mark.parametrize("width, fast", [(8192, True), (8192, False), (2, True)])
def test_expected_marks_below_optimum(width, fast):
    m = small()
    q = class_masses(m)
    optimum = sum(v.sum() - v.max() for v in q.values())
    for rule in ("optimal", "zero"):
        failures = low = high = 0.0
        steps = 24 if width > 2 else 10
        seen = {}
        for path, prob in all_paths(m):
            e = eng.vector(columns(m, path), len(m.p))
            s, y = m.project(e[None])
            s, y = s[0], int(y[0])
            g = int(q[bytes(s)].argmax()) if rule == "optimal" else 0
            if g == y:
                continue
            failures += float(prob)
            key = (bytes(s), y, path.tobytes() if width == 2 else None)
            if key not in seen:
                seen[key] = mark_probability(m, s, path, y, g, width, fast, steps)
            low += float(prob) * seen[key][0]
            high += float(prob) * seen[key][1]
        # The marked rate stays below the optimal error rate, up to the bisection width.
        assert low <= optimum * (1 + 1e-9)
        assert high <= optimum * (1 + 1e-9) + failures * 2.0**-steps
        if rule == "optimal":
            assert np.isclose(failures, optimum, rtol=1e-12)
            if width == 8192:
                assert low >= optimum * (1 - 1e-5)


def test_exact_masses_agree_with_binary_kernel():
    # Single-outcome groups only: the exclusive kernel must find the binary masses.
    text = (
        "R 0 1 2 3\nX_ERROR(0.1) 0 1 2 3\nCX 0 1 2 3\nZ_ERROR(0.05) 1\nX_ERROR(0.07) 1 2\n"
        "M(0.03) 0 1 2 3\nDETECTOR rec[-4] rec[-3]\nDETECTOR rec[-3] rec[-2]\n"
        "DETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-4]"
    )
    binary, grouped = Model(text), ExclusiveModel(text)
    assert max(map(len, grouped.groups)) == 1
    for bits in itertools.product((0, 1), repeat=3):
        s = np.array(bits, np.uint8)
        M, _, scale, _ = eng.trace(binary.gf, s, np.zeros(len(binary.p), np.uint8), 8192, 120.0)
        A, _, scale2, _, _ = grouped.plan.trace(s, None, 8192, 120.0)
        assert np.allclose(M * np.exp(scale), A * np.exp(scale2), rtol=1e-10, atol=1e-18)


def test_exact_optimum_on_a_small_code():
    px, py, pz = 0.02, 0.06, 0.03  # Y-heavy: X and Z parts are strongly correlated
    c, stabs, logicals = surface_code_capacity(px, py, pz)
    # Exact law by enumerating all 4**9 data errors. A check flips if the error
    # anticommutes with it.
    probs = np.array([1 - px - py - pz, px, py, pz])
    xs = np.array([[0, 1, 1, 0][k] for k in range(4)])
    zs = np.array([[0, 0, 1, 1][k] for k in range(4)])
    errs = np.array(list(itertools.product(range(4), repeat=9)))
    ex, ez = xs[errs], zs[errs]
    weight = probs[errs].prod(axis=1)

    def flips(kind, qs):
        part = ez if kind == "X" else ex  # an X check sees Z parts, a Z check sees X parts
        return part[:, qs].sum(axis=1) % 2

    s = sum(flips(k, q) << i for i, (k, q) in enumerate(stabs))
    y = sum(flips(k, q) << i for i, (k, q) in enumerate(logicals))
    q = np.zeros((1 << len(stabs), 4))
    np.add.at(q, (s, y), weight)
    optimum = float((q.sum(1) - q.max(1)).sum())
    ml = q.argmax(axis=1)
    # The audit's model reproduces the exact law.
    m = ExclusiveModel(str(c))
    law = exact_distribution(m)
    for (sv, yv), v in law.items():
        assert abs(float(v) - q[sv, yv]) < 1e-12
    # Decoding the two halves separately ignores the Y correlation. X checks (syndrome
    # bits 0-3) and the X logical (frame bit 0) both see Z parts; the Z half sees X parts.
    halves = np.zeros((16, 2)), np.zeros((16, 2))
    np.add.at(halves[0], (s & 15, y & 1), weight)
    np.add.at(halves[1], (s >> 4, y >> 1), weight)
    index = np.arange(256)
    split = halves[0].argmax(1)[index & 15] | (halves[1].argmax(1)[index >> 4] << 1)
    for table, expect_tight in ((ml, True), (split, False)):
        def decoder(det, table=table):
            return table[det.astype(np.int64) @ (1 << np.arange(det.shape[1]))].astype(np.uint16)

        rate = float(q.sum() - q[np.arange(256), table].sum())
        r = qa.audit(c, decoder, shots=60_000, seed=11, exclusive=True)
        headroom = 1 - optimum / rate
        assert r.upper >= headroom - 1e-12
        if expect_tight:
            assert r.unmarked_share < 0.01
        else:
            assert headroom > 0.1 and r.upper > headroom


def test_interfaces(tmp_path):
    c = pauli_circuit()

    def decoder(s):
        return np.zeros(len(s), np.uint16)

    a = qa.Auditor(c, exclusive=True)
    r = a.evaluate(decoder, shots=3000, seed=4)
    assert r.exclusive and r.failures and r.to_dict()["exclusive"] is True
    assert "exclusive outcomes" in r.summary()
    # Replay of the same draws gives the same counts.
    m = a.model
    e = m.sample(500, np.random.default_rng(9))
    s, y = m.project(e)
    u = np.random.default_rng(10).random(500)
    g = decoder(s)
    rep = a.replay(errors=e.toarray(), syndromes=s, truth=y, uniforms=u, predictions=g)
    marks = m.marks(s, e, y, u, g, 8192, True)
    assert rep.marked == int(marks[:, 1].sum())
    # Offline failures in the model's outcome columns.
    fail = g != y
    data = dict(shots=500, syndromes=s[fail], errors=e.toarray()[fail], truth=y[fail], predictions=g[fail])
    off = a.audit_failures(data, seed=1)
    assert off.exclusive and off.failures == int(fail.sum())
    with pytest.raises(ValueError, match="Omit dem"):
        a.audit_failures(data, dem=c.detector_error_model(approximate_disjoint_errors=True))
    j = next(k for k, g in enumerate(m.groups) if len(g) >= 2)
    two = np.zeros((1, len(m.p)), np.uint8)
    two[0, [m.starts[j], m.starts[j] + 1]] = 1
    with pytest.raises(ValueError, match="mutually exclusive"):
        m.project(two)
    a.close()


def test_checkpoints_remember_the_mode(tmp_path):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2, after_clifford_depolarization=0.01
    )
    ck = tmp_path / "ck"
    args = dict(shots=2048, seed=5, batch_size=512, checkpoint=ck)
    with qa.Auditor(c, exclusive=True) as a:
        first = a.evaluate("pymatching", **args)
        again = a.evaluate("pymatching", **args)
    assert (first.failures, first.marked) == (again.failures, again.marked)
    with qa.Auditor(c) as binary, pytest.raises(ValueError):
        binary.evaluate("pymatching", **args)


def test_workers_panels_and_command_line(tmp_path, monkeypatch, capsys):
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=2,
        after_clifford_depolarization=0.02, before_measure_flip_probability=0.01,
    )
    one = qa.audit(c, "pymatching", shots=4096, seed=3, batch_size=1024, exclusive=True)
    two = qa.audit(c, "pymatching", shots=4096, seed=3, batch_size=1024, workers=2, exclusive=True)
    assert (one.failures, one.marked, one.primary_marked) == (two.failures, two.marked, two.primary_marked)
    # A panel stores the mode, and complete evaluation rebuilds the same model.
    panel = tmp_path / "panel"
    built = qa.build(c, panel, decoder="pymatching", shots=2048, seed=8, exclusive=True)
    meta = json.loads((panel / "public" / "manifest.json").read_text())
    assert meta["model"] == "exclusive"
    pred = qa.predict(panel / "public", "pymatching")
    full = qa.evaluate(panel, pred, complete=True)
    assert full.exclusive and (full.failures, full.marked) == (built.failures, built.marked)
    # Command line.
    path = tmp_path / "c.stim"
    c.to_file(path)
    from qedo.__main__ import main

    monkeypatch.setattr("sys.argv", ["qedo", "run", str(path), "--exclusive", "--decoder", "pymatching",
                                     "--shots", "2048", "--seed", "3", "--json"])
    main()
    out = json.loads(capsys.readouterr().out)
    assert out["exclusive"] is True and out["shots"] == 2048


def test_refused_inputs():
    with pytest.raises(ValueError, match="cannot compile"):
        ExclusiveModel("R 0\nHERALDED_ERASE(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match="no stochastic"):
        ExclusiveModel("R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match="True or False"):
        qa.Auditor(pauli_circuit(), exclusive=1)
    long_chain = "R 0 1 2 3 4 5 6 7 8\nE(0.001) X0\n" + "".join(
        f"ELSE_CORRELATED_ERROR(0.001) {' '.join(f'X{q}' for q in range(9) if k >> q & 1)}\n" for k in range(1, 300)
    ) + "M 0 1 2 3 4 5 6 7 8\n" + "".join(f"DETECTOR rec[-{i + 1}]\n" for i in range(9)) + "OBSERVABLE_INCLUDE(0) rec[-1]"
    with pytest.raises(ValueError, match="at most 255"):
        ExclusiveModel(long_chain)
