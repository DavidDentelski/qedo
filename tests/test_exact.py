# SPDX-License-Identifier: AGPL-3.0-only
import numpy as np
from qec_audit._gf import FrontierDecoder

from qec_audit._engine import trace, weights


def bits(n):
    return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def pack(B):
    return np.asarray(B, dtype=np.int64) @ (1 << np.arange(B.shape[1]))


def verify(H, L, p, wide):
    m = FrontierDecoder.from_parity_check(H, L, p, m_screen=None, K=256, deltas=(10.0, 15.0))
    E = bits(len(p))
    v = pack(E @ H.T % 2)
    y = pack(E @ L.T % 2)
    q = np.zeros((1 << len(H), 1 << len(L)))
    np.add.at(q, (v, y), np.where(E, p, 1 - p).prod(axis=1))
    p = m._marg_p1
    e = bits(len(p))
    s = pack((m.model.D_A @ e.T).T % 2)
    z = pack((m.model.O_A @ e.T).T % 2)
    prob = np.where(e, p, 1 - p).prod(axis=1)
    q2 = np.zeros_like(q)
    np.add.at(q2, (s, z), prob)
    assert np.allclose(q, q2, atol=1.0e-14, rtol=1.0e-12)
    for K, delta in [(128 if wide else 2, 8.0), (8192 if wide else 256, 120.0)]:
        exact = delta == 120.0
        tot = 0
        tagcount = 0
        maxerr = 0
        for h in range(len(q)):
            v = bits(len(H))[h]
            ids = np.flatnonzero(s == h)
            if wide:
                ids = np.unique(np.r_[ids[::317], ids[z[ids] == 4095], ids[z[ids] == 0]])
            M, t, sc, n = trace(m, v, e[ids[0]], K, delta)
            a = M * np.exp(sc)
            maxerr = max(maxerr, float(np.max(np.abs(a - q[h]))))
            assert np.all(a <= q[h] * (1 + 1e-10) + 1e-17)
            if exact:
                assert np.allclose(a, q[h], atol=1e-16, rtol=1.0e-11)
            tags = []
            for i in ids:
                M1, t1, sc1, n1 = trace(m, v, e[i], K, delta)
                assert np.array_equal(M1, M) and sc == sc1 and n1 == n
                assert np.all((t1 == z[i]) | (t1 == -1))
                if exact:
                    assert np.all(t1 == z[i])
                tags.append(t1)
            tags = np.array(tags)
            tagcount += len(tags)
            if not wide:
                Q = np.zeros_like(a)
                for j in range(2):
                    ok = tags[:, j] >= 0
                    np.add.at(Q[j], tags[ok, j], prob[ids[ok]])
                assert np.allclose(Q, a, rtol=1e-11, atol=1e-16)
                for g in range(len(q[h])):
                    w = weights(M, g)
                    counted = (w[:, z[ids]].T * (tags >= 0)).max(1) @ prob[ids]
                    optimum = q[h].sum() - q[h].max()
                    assert counted <= optimum + 1.0e-12
                    if exact:
                        assert counted >= optimum * (1.0 - 2.0e-7)
            tot += a.max(0).sum()
        print(
            "bits",
            len(L),
            "K",
            K,
            "paths",
            len(E),
            "tags tested",
            tagcount,
            "mass",
            tot,
            "max mass deficit",
            maxerr,
            flush=True,
        )


def test_exact_paths():
    verify(
        np.ones((1, 13), np.uint8),
        np.eye(13, dtype=np.uint8)[:12],
        np.linspace(0.29, 0.44, 13),
        True,
    )
    U = bits(5)[[1, 2, 3, 5, 7, 9, 14, 18, 19, 25]].T.copy()
    verify(U[:2], U[2:], np.linspace(0.01, 0.30, 10), False)
