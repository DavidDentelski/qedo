# SPDX-License-Identifier: AGPL-3.0-only
"""Re-audit the locked toric draws with the public QEC Audit package.

Checks both lock manifests against their published hashes, then runs the public audit
(width 8,192, fast and reference engines) on every failure of each decoder's stored
predictions. It compares the marks one by one with the original study and recomputes
the blind brackets with the original error budget. No decoder runs here.

Usage: python toric/public_audit.py OUTPUT.json [--workers N]
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta
import qec_audit as qa
from qec_audit._model import Model

HERE = Path(__file__).resolve().parent / "experiment"
LOCKS = {
    4: "1f214b53f82608ee4f690acb60eeab7437947d4b810fc080fb930a067ceb9f8c",
    6: "ae63941793d99d92555e554030600914f0eebd3cd835d20495309bf5f0b4f05c",
}
ALPHA = 0.05 / 8  # per endpoint, as in the original design
WIDTH = 8192
NAMES = ["UIUF", "GF"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(d):
    lock = HERE / f"d{d}" / "SHA256SUMS"
    assert sha(lock) == LOCKS[d], "lock manifest changed"
    for line in lock.read_text().splitlines():
        digest, name = line.split("  ")
        assert sha(HERE / name) == digest, name
    text = (HERE / f"d{d}" / "model.stim").read_text()
    with np.load(HERE / f"d{d}" / "draws.npz", allow_pickle=False) as raw:
        arrays = {k: raw[k] for k in ("errors", "s", "truth", "u", "pred", "marks")}
    bounds = json.loads((HERE / f"d{d}" / "bounds.json").read_text())
    return text, arrays, bounds


_W = None


def _init(text, e, s, y, u, pred):
    global _W
    os.environ["OMP_NUM_THREADS"] = "1"
    _W = (Model(text), e, s, y, u, pred)


def _chunk(job):
    col, ids, fast = job
    model, e, s, y, u, pred = _W
    skip = np.ones(len(y), bool)
    skip[ids] = False
    t = time.process_time()
    out = model.marks(s, e, y, u, pred[:, col].astype(np.uint16), WIDTH, fast, skip=skip)
    return col, fast, ids, out[ids], time.process_time() - t


def lower(x, n, a):
    return 0.0 if not x else float(beta.ppf(a, x, n - x + 1))


def upper(x, n, a):
    return 1.0 if x == n else float(beta.isf(a, x + 1, n - x))


def switch_gain_low(a, b, alpha):
    """Original lower endpoint: gain from switching from decoder a to decoder b."""
    f = int(a.sum())
    x = int((a & ~b).sum())
    y = int((b & ~a).sum())
    q = upper(y, f + y, alpha / 2)
    odds = q / (1 - q) if q < 1 else float("inf")
    return max(0.0, lower(x, f, alpha / 2) - odds)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    report = dict(qec_audit=qa.__version__, width=WIDTH, alpha_per_endpoint=ALPHA, rows=[])
    for d in (4, 6):
        text, A, bounds = load(d)
        e, s, y, u, pred, orig = (A[k] for k in ("errors", "s", "truth", "u", "pred", "marks"))
        y = y.astype(np.uint16)
        model = Model(text)
        s2, y2 = model.project(e)
        assert np.array_equal(s2, s) and np.array_equal(y2, y), "draws disagree with the model"
        model.close()
        jobs = []
        for col in (0, 1):
            ids = np.flatnonzero(pred[:, col] != y)
            for fast in (True, False):
                jobs += [(col, part, fast) for part in np.array_split(ids, args.workers * 4) if len(part)]
        new = {(c, f): np.zeros((len(y), 3), np.uint8) for c in (0, 1) for f in (True, False)}
        cpu = dict.fromkeys(new, 0.0)
        with ProcessPoolExecutor(args.workers, initializer=_init,
                                 initargs=(text, e, s, y, u, pred)) as ex:
            for col, fast, ids, out, c in ex.map(_chunk, jobs):
                new[(col, fast)][ids] = out
                cpu[(col, fast)] += c
        fail = pred != y[:, None]
        for col in (0, 1):
            fast_m, ref_m = new[(col, True)], new[(col, False)]
            assert np.array_equal(fast_m[:, 1], ref_m[:, 1]), "fast and reference engines disagree"
            m_new = fast_m[:, 1].astype(bool)
            m_old = orig[:, col].astype(bool)
            assert not np.any(m_new & ~fail[:, col])
            f = int(fail[:, col].sum())
            row = dict(
                d=d, decoder=NAMES[col], failures=f,
                original_marked=int(m_old.sum()), public_marked=int(m_new.sum()),
                public_primary_marked=int(fast_m[:, 0].sum()),
                regional_attempts=int(fast_m[:, 2].sum()),
                marked_only_original=int((m_old & ~m_new).sum()),
                marked_only_public=int((m_new & ~m_old).sum()),
                original_bracket=bounds[NAMES[col]]["headroom"],
                public_bracket=[switch_gain_low(fail[:, col], fail[:, 1 - col], ALPHA),
                                upper(f - int(m_new.sum()), f, ALPHA)],
                cpu_s_fast=cpu[(col, True)], cpu_s_reference=cpu[(col, False)],
            )
            report["rows"].append(row)
            print(json.dumps(row), flush=True)
    with args.output.open("x") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
