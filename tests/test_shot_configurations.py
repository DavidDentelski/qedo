# SPDX-License-Identifier: AGPL-3.0-only
"""Noise that changes from shot to shot (docs/API.md): audit each configuration, pool the counts."""

from collections import Counter

import numpy as np
import stim

import qedo as qa

# Rotated d=3 code with perfect readout before and after one round of noise, as in
# test_exclusive. Qubits 0-8 row by row; qubit 9 is a noiseless logical reference.
X = [[1, 2, 4, 5], [3, 4, 6, 7], [0, 1], [7, 8]]
Z = [[0, 1, 3, 4], [4, 5, 7, 8], [2, 5], [3, 6]]
STABS = [("X", q) for q in X] + [("Z", q) for q in Z]
LOGICALS = [("X", [0, 3, 6]), ("Z", [0, 1, 2])]
BASE = (0.01, 0.01, 0.01)  # px, py, pz on every data qubit
LOSS = 0.3  # each losable qubit is found lost with this probability
PARTNER = {4: 5, 0: 1}  # losable qubit and the neighbour its loss can hit as well
CHAIN = (0.3, 0.3, 0.2)  # conditional E / ELSE probabilities of the hidden loss time


def chain(q):
    """Loss chain of qubit q: (absolute probability, Pauli error) per exclusive outcome."""
    a, b, c = CHAIN
    return [(a, {q: "Z"}), ((1 - a) * b, {q: "Z", PARTNER[q]: "Z"}), ((1 - a) * (1 - b) * c, {q: "X"})]


def circuit(lost):
    """The circuit of one configuration: base noise plus one loss chain per lost qubit."""
    checks = STABS + [(k, q + [9]) for k, q in LOGICALS]
    mpp = "MPP " + " ".join("*".join(f"{k}{q}" for q in qs) for k, qs in checks)
    lines = [mpp, "PAULI_CHANNEL_1(%g, %g, %g) " % BASE + " ".join(map(str, range(9)))]
    a, b, c = CHAIN
    for q in lost:
        p = PARTNER[q]
        lines += [f"E({a}) Z{q}", f"ELSE_CORRELATED_ERROR({b}) Z{q} Z{p}", f"ELSE_CORRELATED_ERROR({c}) X{q}"]
    lines.append(mpp)
    n = len(checks)
    for i in range(len(STABS)):
        lines.append(f"DETECTOR rec[{i - n}] rec[{i - 2 * n}]")
    for k in range(2):
        i = len(STABS) + k
        lines.append(f"OBSERVABLE_INCLUDE({k}) rec[{i - n}] rec[{i - 2 * n}]")
    return stim.Circuit("\n".join(lines))


def effect(error):
    """Syndrome index and logical frame of a data error {qubit: 'X' | 'Y' | 'Z'}."""
    xs = {q for q, k in error.items() if k in "XY"}
    zs = {q for q, k in error.items() if k in "ZY"}

    def flip(kind, qs):  # an X check sees Z parts, a Z check sees X parts
        return len((zs if kind == "X" else xs) & set(qs)) % 2

    s = sum(flip(k, q) << i for i, (k, q) in enumerate(STABS))
    y = sum(flip(k, q) << i for i, (k, q) in enumerate(LOGICALS))
    return s, y


def law(lost):
    """Exact joint probability q[syndrome, frame] of one configuration, independent of QEDO."""
    sources = [[(BASE[0], {j: "X"}), (BASE[1], {j: "Y"}), (BASE[2], {j: "Z"})] for j in range(9)]
    sources += [chain(q) for q in lost]
    q = np.zeros((256, 4))
    q[0, 0] = 1.0
    S, Y = np.arange(256)[:, None], np.arange(4)[None, :]
    for outcomes in sources:
        new = q * (1 - sum(p for p, _ in outcomes))
        for p, error in outcomes:
            s, y = effect(error)
            new += p * q[S ^ s, Y ^ y]
        q = new
    return q


def table_decoder(table):
    def decoder(det):
        return table[det.astype(np.int64) @ (1 << np.arange(det.shape[1]))].astype(np.uint16)

    return decoder


def test_pooled_audit_of_heralded_configurations():
    # Configurations drawn as in a loss simulation; a configuration drawn k times runs once
    # with k * n shots.
    rng = np.random.default_rng(0)
    draws = Counter(tuple(q for q in PARTNER if rng.random() < LOSS) for _ in range(40))
    assert len(draws) == 4
    n = 1500
    ignore = law(()).argmax(axis=1)  # optimal without loss, blind to which qubits were lost
    for told in (True, False):
        shots = failures = marked = 0
        optimal = rate = 0.0  # exact pooled counts expected per n shots
        for i, (lost, k) in enumerate(sorted(draws.items())):
            q = law(lost)
            table = q.argmax(axis=1) if told else ignore
            r = qa.audit(circuit(lost), table_decoder(table), shots=k * n, seed=20 + i, exclusive=True)
            shots += r.shots
            failures += r.failures
            marked += r.marked
            optimal += k * float((q.sum(1) - q.max(1)).sum())
            rate += k * float(q.sum() - q[np.arange(256), table].sum())
        assert shots == 40 * n
        headroom = 1 - optimal / rate
        upper = qa.upper_bound(failures, marked)
        assert upper >= headroom - 1e-12
        # Marked failures are no more frequent than optimal failures.
        assert marked <= n * optimal + 4 * np.sqrt(n * optimal)
        if told:  # the optimal decoder told the configuration: nothing to gain
            assert headroom < 1e-12 and failures - marked < 0.02 * failures
        else:  # blind to the loss: real headroom, which the pooled bound covers
            assert headroom > 0.1 and upper > headroom
