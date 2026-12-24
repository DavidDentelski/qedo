# SPDX-License-Identifier: AGPL-3.0-only
"""Passive path audit only, adapted from the 2026 research engine."""

import itertools
import numpy as np
from ._gf import FrontierDecoder, _native

MENU = (("switch", 480, 16384), ("switch", 1024, 32768), ("kernel", 320, 16384))


def trace(m, v, e, K=8192, delta=16.0, beta=0.40, fast=True):

    p = m._marg_p1
    r = _native.v2_decode_frontier(
        m._ha[0],
        m._pf,
        m._ha[1],
        m._pr,
        m._remap_f2r,
        m._eng,
        p,
        np.ascontiguousarray(v, np.uint8),
        K,
        float(delta),
        0.0,
        0.0,
        24,
        0.85,
        12.0,
        8.0,
        beta,
        1.0,
        1.0,
        int(fast),
        int(fast),
        0,
        0,
        1,
        0,
        np.asarray(e, np.uint8).tobytes(),
        m.model.O_A.shape[0] if fast else 12,
    )
    a = r["audit"]
    n = 1 << m.model.O_A.shape[0]
    assert n <= 4096 and m._marg_off == 0
    z = np.frombuffer(a[0], np.float64).reshape(2, n if fast else 4096)
    assert np.all(z[:, n:] == 0) and np.isfinite(z).all() and np.all(z >= 0)
    mass = z[:, :n].copy()
    tags = np.asarray(a[1:3], int)
    scale = a[3] + np.log1p(-p).sum()
    for y, lp in r["classes"]:
        if mass[:, y].max() > 1.0e-250:
            assert abs(lp - np.log(mass[:, y].max()) - scale) < 1.0e-5, (
                lp,
                y,
                mass[:, y],
                scale,
            )
    return mass, tags, scale, r["transitions"]


def weights(mass, g):
    """Price the sets using only fixed inputs and syndrome-dependent retained masses."""
    assert len(mass) == 2 and 0 <= g < mass.shape[1]
    a = mass.max(axis=0)
    b = int(a.argmax())
    cap = np.full_like(a, a[b])
    cap[b] = a[g]
    cap[g] = 0
    cap[cap < 1.0e-180] = 0
    cap *= 1.0 - 1.0e-7
    first = mass.argmax(axis=0)
    w = np.zeros_like(mass)
    j = np.arange(len(a))
    rem = cap.copy()
    for d in [first, 1 - first]:
        v = mass[d, j]
        val = np.minimum(1.0, np.divide(rem, v, where=v > 1.0e-180, out=np.zeros_like(v)))
        w[d, j] = val
        rem = np.maximum(0.0, rem - val * v)
    assert np.all((mass * w).sum(axis=0) <= cap * (1 + 1.0e-12))
    return w


def probability(mass, g, tag, y):
    assert np.all((tag == -1) | (tag == y))
    return float(np.max(weights(mass, g)[:, y] * (tag == y)))


def rep(m, v, K=8192):
    r = _native.v2_decode_frontier(
        m._ha[0],
        m._pf,
        m._ha[1],
        m._pr,
        m._remap_f2r,
        m._eng,
        m._marg_p1,
        np.ascontiguousarray(v, np.uint8),
        K,
        16.0,
        0.0,
        0.0,
        24,
        0.85,
        12.0,
        8.0,
        0.4,
        1.0,
        1.0,
        0,
        0,
        0,
        0,
        1,
        1,
    )
    return r["reps"]


def vector(ix, n):
    x = np.zeros(n, np.uint8)
    x[ix] = 1
    return x


def check(D, L, e, v, y):
    assert np.array_equal(D @ e % 2, v)
    assert int((L @ e % 2) @ (1 << np.arange(L.shape[0]))) == int(y)


def lookup(D, L, unique=True):
    def bits(A, i):
        return sum(1 << int(x) for x in A.indices[A.indptr[i] : A.indptr[i + 1]])

    sig = [(bits(D, i) << L.shape[0]) | bits(L, i) for i in range(D.shape[1])]
    table = {s: i for i, s in enumerate(sig)}
    assert len(table) == len(sig) or not unique
    return sig, table, D.tocsr(), L.tocsr()


def expand(A, sig, table, D, L):
    # For target h, one side of every matching pair must contain its high bit.
    def match(h):
        if not h:
            return
        bit = h.bit_length() - 1
        M, i = (D, bit - L.shape[0]) if bit >= L.shape[0] else (L, bit)
        for a in M.indices[M.indptr[i] : M.indptr[i + 1]]:
            b = table.get(h ^ sig[a])
            if b is not None:
                J.update([int(a), int(b)])

    J = set(A)
    for a in A:
        match(sig[a])
    for a, b in itertools.combinations(A, 2):
        match(sig[a] ^ sig[b])
    return J


def bp(D, p, v):
    d = D.tocsr()
    ids = d.indices
    rows = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    prior = np.log((1 - p) / p)
    incoming = np.zeros(len(ids))
    sign = np.where(v, -1.0, 1.0)
    llrs = []
    for i in range(16):
        llr = prior + np.bincount(ids, weights=incoming, minlength=prior.size)
        terms = np.tanh((llr[ids] - incoming) * 0.5)
        negative = np.bincount(rows, weights=terms < 0, minlength=len(v)).astype(int)
        mag = np.log(np.maximum(abs(terms), 1.0e-16))
        logprod = np.bincount(rows, weights=mag, minlength=len(v))
        sgn = (sign * (1 - 2 * (negative % 2)))[rows] * np.where(terms < 0, -1.0, 1.0)
        msg = 2 * np.arctanh(sgn * np.exp(np.minimum(logprod[rows] - mag, -1.0e-10)))
        incoming = 0.35 * incoming + 0.65 * msg
        if i in (1, 3, 7, 11, 15):
            llrs.append(prior + np.bincount(ids, weights=incoming, minlength=prior.size))
    return np.stack(llrs)


def select(D, p, v):
    sc = bp(D, p, v)
    score = 0.55 * sc.min(axis=0) + 0.45 * sc[1:].mean(axis=0)
    return np.argsort(score, kind="stable")


def on_set(D, L, p, x, v, y, k, J, K=4096, dl=16.0, beta=0.40, fast=True):

    J = np.sort(J)
    d = D[:, J]
    active = np.unique(d.indices)
    d = d[active, :]
    logical = L[:, J]
    e = x[J]
    # v_J = v minus the contribution of revealed columns. y_J the analogous frame.
    red = d @ e % 2
    yz = int((logical @ e % 2) @ (1 << np.arange(L.shape[0])))
    kz = yz ^ y ^ k
    m = FrontierDecoder.from_parity_check(
        d, logical, p[J], m_screen=None, K=256, deltas=(10.0, 15.0)
    )
    assert (d != m.model.D_A).nnz == 0 and (logical != m.model.O_A).nnz == 0
    assert np.array_equal(p[J], m._marg_p1)
    M, T, scale, tr = trace(m, red, e, K, dl, beta, fast)
    assert np.all((T < 0) | (T == yz))
    cmp = M[:, [kz, yz]]

    return dict(
        nJ=len(J),
        fixed_on=int(x.sum() - e.sum()),
        tag=int(max(T) >= 0),
        class_y=float(cmp[:, 1].max()),
        class_k=float(cmp[:, 0].max()),
        scale=float(scale),
        af=float(cmp[0, 1]),
        ar=float(cmp[1, 1]),
        tf=int(T[0] == yz),
        tr=int(T[1] == yz),
    )


def rate(r):
    k = float(r["class_k"])
    return sum(
        (k / float(r["a" + d]) * 0.5 if int(r["t" + d]) and float(r["a" + d]) > 1e-180 else 0.0)
        for d in "fr"
    )


def truth_weights(mass, y, payer):
    """Same ordered capped allocation as weights(), restricted to one wrong label."""
    col = mass[:, y]
    first = int(col[1] > col[0])
    cap = float(mass[:, payer].max())
    rem = cap * (1.0 - 1.0e-7) if cap >= 1.0e-180 else 0.0
    w = np.zeros(2)
    for j in (first, 1 - first):
        den = float(col[j])
        if den > 1.0e-180:
            w[j] = min(1.0, rem / den)
            rem = max(0.0, rem - den * w[j])
    assert float(col @ w) <= cap * (1.0 + 1.0e-12)
    return w


def audit_path(model, cache, syndrome, path, truth, guess, uniform, width, fast):
    """Return primary and final marks. All inputs have passed model validation."""
    M, T, _, _ = trace(model, syndrome, path, width, 16.0, 0.40, fast)
    return allocate(
        M, T, truth, guess, uniform, fast,
        lambda payer, use: _regions(cache, model, syndrome, path, truth, payer, width, fast, use),
    )


def allocate(M, T, truth, guess, uniform, fast, regions):
    """Primary allocation, then the regional searches, with one uniform for the failure.

    regions(payer, use_representatives) yields one row per entry of MENU. Shared by the
    binary and the exclusive models.
    """
    assert guess != truth
    assert np.all((T == -1) | (T == truth))
    b = int(M.max(axis=0).argmax())
    payer = guess if b == truth else b
    # Compute the allocation once. An early primary hit cannot be undone.
    W = truth_weights(M, truth, payer) if fast else weights(M, guess)[:, truth]
    q = float(np.max(W * (T == truth)))
    if q > uniform:
        return True, True, False
    h = float(M[:, truth] @ W)
    cap = float(M[:, payer].max())
    assert h <= cap * (1 + 1e-10)
    slack = 1 - h / cap if cap > 1e-180 else float(h == 0)
    alpha = max(0.0, slack - 1.0e-7)
    if alpha <= 1.0e-9:
        return False, False, False
    for row in regions(payer, min(M[:, truth].max(), cap) > 0):
        gain = rate(row) * alpha * (1.0 - 1.0e-7) / len(MENU)
        assert np.isfinite(gain) and gain >= 0
        q = min(1.0, q + gain)
        if q > uniform:
            return False, True, True
    return False, False, True


def _regions(cache, model, syndrome, path, truth, payer, width, fast, use):
    D, L, p, index = cache
    reps = rep(model, syndrome, K=width) if use else {}
    for lab in (truth, payer):
        if lab in reps:
            check(D, L, vector(reps[lab], len(p)), syndrome, lab)
    a, z = set(reps.get(truth, [])), set(reps.get(payer, []))
    ranking = select(D, p, syndrome)
    switch = expand(a ^ z, *index)
    for mode, n, k in MENU:
        seed = switch if mode == "switch" else expand(a | z, *index)
        cols = np.array(sorted(seed | set(ranking[:n])), dtype=np.intp)
        yield on_set(D, L, p, path, syndrome, truth, payer, cols, k, 18.0, 0.40, fast)
