"""Offline parity and timing on the locked toric data. No sample generation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import stim
import qec_audit as qa

LOCKS = {
    4: "1f214b53f82608ee4f690acb60eeab7437947d4b810fc080fb930a067ceb9f8c",
    6: "ae63941793d99d92555e554030600914f0eebd3cd835d20495309bf5f0b4f05c",
}


def verify(archive, d, repeats):
    with zipfile.ZipFile(archive) as z:
        root = "Toric_blind/experiment/"
        lock = z.read(f"{root}d{d}/SHA256SUMS")
        assert hashlib.sha256(lock).hexdigest() == LOCKS[d]
        data = {}
        for line in lock.decode().splitlines():
            digest, key = line.split("  ")
            b = z.read(root + key)
            assert hashlib.sha256(b).hexdigest() == digest
            data[key] = b
    c = stim.Circuit(data[f"d{d}/model.stim"].decode())
    with np.load(io.BytesIO(data[f"d{d}/draws.npz"]), allow_pickle=False) as raw:
        e, s, y, u = [raw[x] for x in ("errors", "s", "truth", "u")]
    t = time.perf_counter()
    a = qa.Auditor(c)
    model = a.model
    s2, y2 = model.project(e)
    assert np.array_equal(s2, s) and np.array_equal(y2, y)
    setup = time.perf_counter() - t
    report = dict(
        d=d,
        draws=len(s),
        setup_s=setup,
        policy="Public GF reanalysis, audit K=8192",
        decoders=[],
    )
    with qa.PublicGF(c, ("gf", "gf256")) as reader:
        report["predictor"] = reader.info
        arms = reader.predict(s)
    for key, name in [("gf", "GF-default"), ("gf256", "GF256")]:
        pred, ok, cpu = arms[key]
        f = int((pred != y).sum())
        baseline = None
        times = {False: [], True: []}
        for rep in range(repeats):
            for fast in (False, True) if rep % 2 == 0 else (True, False):
                t = time.process_time()
                result = model.marks(s, e, y, u, pred, 8192, fast)
                times[fast].append(time.process_time() - t)
                if baseline is None:
                    baseline = result[:, 1].copy()
                change = int((result[:, 1] != baseline).sum())
                assert change == 0, (d, name, fast, change)
        n = int(result[:, 1].sum())
        bound = qa.upper_bound(f, n, 1 - 0.05 / 8)
        row = dict(
            decoder=name,
            decoder_cpu_s=cpu,
            nonconverged=int((~ok).sum()),
            failures=f,
            marked=n,
            mark_disagreements=0,
            upper=bound,
            reference_cpu_s=times[False],
            fast_cpu_s=times[True],
            median_speed_ratio=float(np.median(times[False]) / np.median(times[True])),
        )
        report["decoders"].append(row)
        print(row, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    body = [verify(args.archive, d, args.repeats) for d in (4, 6)]
    with args.output.open("x") as f:
        json.dump(body, f, indent=2, allow_nan=False)
        f.write("\n")
