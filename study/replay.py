"""Replay the original batch RNG streams and validate every stored alignment anchor."""

import hashlib
import json
import time

import numpy as np
from archive import STUDY, check, raw, sha, witnesses
from engine.multi.panel import Pair

from qec_audit import _engine as witness
from qec_audit._model import Model


class Setting:
    def __init__(self, root, s, *, inputs_only=False):
        self.root = root
        self.s = s
        self.models = {}
        self.clients = {}
        self.public = None
        k = s["key"]
        hashes = json.loads((STUDY / "plans/circuits.json").read_bytes())
        archived = json.loads((STUDY / "plans/archived-circuits.json").read_bytes())
        for b in s["bases"]:
            p = STUDY / "circuits" / f"{k}_{b}.stim"
            check(sha(p) == hashes[p.name], "circuit changed")
            if s["part"] == "main":
                check(
                    sha(root / "main/reusable/public" / p.name) == archived[p.name],
                    "archived circuit differs",
                )
            self.models[b] = Model(p.read_text())
            # The historical public panel stored Stim's rounded display form.
            # Check it separately from the exact circuit used for sampling and prediction.
            check(
                hashlib.sha256(str(self.models[b].c).encode()).hexdigest() == archived[p.name],
                f"{p.name} differs from original circuit display",
            )
            if not inputs_only:
                self.clients[b] = Pair(self.models[b].c, b)
        if s["part"] == "main":
            with np.load(root / "main/reusable/public" / f"{k}.npz", allow_pickle=False) as f:
                self.public = f["basis"], f["bits"], int(f["detectors"])

    def close(self):
        for p in self.clients.values():
            p.close()

    def inputs(self, j, expected):
        """Regenerate and validate a single archived batch, without running a decoder."""
        s = self.s
        k = s["key"]
        start = j * s["batch"]
        t = time.process_time()
        r, z, h = raw(self.root, s, j)
        check(h == expected, "checkpoint modified")
        stable, traces = witnesses(s, j, r, z)
        n = r["n"]
        tag = int.from_bytes(hashlib.sha256(k.encode()).digest()[:4], "little")
        rb, rng, ru = (np.random.default_rng([r["seed"], tag, j, i]) for i in range(3))
        pick = rb.integers(len(s["bases"]), size=n)
        u = ru.random(n)
        parts = []
        sig = hashlib.sha256()
        sig.update(u.tobytes())
        for jbasis, b in enumerate(s["bases"]):
            ids = np.flatnonzero(pick == jbasis)
            if not len(ids):
                continue
            m = self.models[b]
            e = m.sample(len(ids), rng)
            det, y = m.project(e)
            check(
                np.array_equal(y, z["y"][ids]) and np.all(z["basis"][ids] == "XZ".index(b)),
                f"{k}/{j} basis or truth",
            )
            if self.public is not None:
                bb, bits, d = self.public
                check(
                    d == m.c.num_detectors
                    and np.array_equal(bb[start + ids], z["basis"][ids])
                    and np.array_equal(
                        np.packbits(det, axis=1, bitorder="little"), bits[start + ids]
                    ),
                    f"{k}/{j} public panel",
                )
            for a in (ids, e.indices, e.indptr, det, y):
                sig.update(a.tobytes())
            for ii, i in enumerate(ids):
                a = traces.get(i)
                if a is not None:
                    check(
                        a["u"] == u[i]
                        and a["v"] == np.flatnonzero(det[ii]).tolist()
                        and a["e"] == e.indices[e.indptr[ii] : e.indptr[ii + 1]].tolist(),
                        f"{k}/{j}/{i} bad path",
                    )
            parts.append((b, ids, e, det))
        prep = time.process_time() - t
        return r, z, h, stable, parts, u, sig.hexdigest(), prep

    def batch(self, j, expected):
        r, z, h, stable, parts, u, alignment, prep = self.inputs(j, expected)
        s = self.s
        k = s["key"]
        start = j * s["batch"]
        n = r["n"]
        frames = np.empty((2, n), np.uint16)
        ok = np.empty((2, n), bool)
        cpu = np.zeros(2)
        for b, ids, _, det in parts:
            for a, (g, c, elapsed) in enumerate(self.clients[b].decode(det)):
                frames[a, ids] = g
                ok[a, ids] = c
                cpu[a] += elapsed
        main = s["part"] == "main"
        old = "GF256" if main else "Split" if k.startswith("bb_") else None
        arm = int(main)
        fr = []
        delta = None
        miss = None
        if old:
            fr = (np.flatnonzero(frames[arm] != z[old]) + start).tolist()
            miss = r["missing"] if main else r["flags"]["Split"]
            delta = int((~ok[arm]).sum()) - miss
        meta = dict(
            key=k,
            batch=j,
            sha=h,
            alignment=alignment,
            n=n,
            prep_s=prep,
            gf_s=cpu[0],
            gf256_s=cpu[1],
            nc0=int((~ok[0]).sum()),
            nc256=int((~ok[1]).sum()),
            compare=old,
            frame_diff=fr if old else None,
            old_nc=miss,
            nc_delta=delta,
            predictor_rss_kib=max(c.client.peak_kib for c in self.clients.values()),
        )
        return meta, z, stable, parts, u, frames, ok

    def audit_one(self, b, det, path, y, g, u):
        m = self.models[b]
        return int(
            witness.audit_path(m.gf, m.cache, det, path, int(y), int(g), float(u), 8192, True)[
                1
            ]
        )
