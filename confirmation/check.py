"""Check the public GF headline from shot-level outputs using only NumPy and SciPy."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent


def check():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    plan = json.loads((ROOT / "plan.json").read_bytes())
    rows = list(csv.DictReader((ROOT / "intervals.csv").read_text().splitlines()))
    by = {(r["key"], r["decoder"]): r for r in rows}
    assert len(rows) == len(by) == 108
    manifest = {s[66:]: s[:64] for s in (ROOT / "SHA256SUMS").read_text().splitlines()}
    tail = 0.05 / (2 * len(rows))
    assert tail == plan["primary_tail"]
    wins = {"GF-default": [0, 0], "GF256": [0, 0]}
    total = 0
    for k, spec in plan["settings"].items():
        name = f"raw/{k}.npz"
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name], k
        with np.load(path, allow_pickle=False) as data:
            bits = np.unpackbits(data["bits"], axis=1, bitorder="little").astype(bool)
        n = len(bits)
        assert n == spec["shots"]
        total += n
        truth, trigger, mark = bits[:, 1], bits[:, 14], bits[:, 16]
        # Default, Tesseract, BP+OSD-4 and (on surface codes) the two matchers.
        donors = [2, 4, 5] + ([7, 8] if k.startswith("s") else [])
        assert np.array_equal(trigger, (bits[:, donors] != truth[:, None]).any(axis=1))
        assert not np.any(mark & ~trigger)
        for arm, column in (("GF-default", 2), ("GF256", 3)):
            failed = bits[:, column] != truth
            f = int(failed.sum())
            m = int((failed & mark).sum())
            r = by[k, arm]
            assert (f, m) == (int(r["failures"]), int(r["candidate_marked"]))
            # Clopper-Pearson upper limit for unmarked failures conditional on failure.
            paired = beta.isf(tail, f - m + 1, m) if m else 1.0
            lower_mark = beta.ppf(tail / 2, m, n - m + 1) if m else 0.0
            upper_fail = beta.isf(tail / 2, f + 1, n - f) if f < n else 1.0
            separate = 1 - lower_mark / upper_fail
            for i, (field, rate) in enumerate((("high", paired), ("conventional", separate))):
                assert math.isclose(rate, float(r[field]), abs_tol=1e-12), (k, arm, field)
                wins[arm][i] += int(rate < 0.05)
    assert total == 6_130_000 and len(plan["settings"]) == 18
    print(f"Checked {total:,} new shots.")
    for arm, (paired, separate) in wins.items():
        print(f"{arm} below 5%   paired {paired}/18   separate {separate}/18")


if __name__ == "__main__":
    check()
