"""Public GF-only reference panels. All rates and changes are fractions."""

import os
import json
from pathlib import Path
import numpy as np
from scipy.special import betaincinv, betainccinv
from ._model import integer, labels
from ._result import probability
from ._storage import file_hash
from ._multibit import validate, evidence
from .public import PIN

SCHEMA = "qec-audit-public-gf-v1"
DEFAULT = "GF-default"
ALT = "GF256"


def _catalog():
    root = os.environ.get("QEDO_REFERENCES") or os.environ.get("QEC_AUDIT_REFERENCES")
    if not root:
        if os.environ.get("QEDO_PILOT") or os.environ.get("QEC_AUDIT_PILOT"):
            raise ValueError("Legacy references are incompatible. Set QEDO_REFERENCES.")
        return None, {}
    root = Path(root)
    p = root / "references.json"
    if not p.is_file():
        raise ValueError(
            "Expected versioned public GF references. Legacy files are incompatible."
        )
    obj = json.loads(p.read_bytes())
    if (
        obj.get("schema") != SCHEMA
        or obj.get("commit") != PIN["commit"]
        or obj.get("mode") != "reanalysis"
    ):
        raise ValueError("Expected a public GF v1 reanalysis manifest")
    return root, obj["cases"]


def cases():
    """Return available completed public GF cases."""
    return sorted(_catalog()[1])


def _path(key, area, suffix=".npz"):
    root, rows = _catalog()
    if key not in rows or Path(key).name != key or key in (".", ".."):
        raise ValueError("Unknown reference case")
    rec = rows[key]
    name = f"{area}/{key}{suffix}"
    path = root / name
    if name not in rec["files"] or file_hash(path) != rec["files"][name]:
        raise ValueError("Invalid or missing reference file " + name)
    return path, rec


def inputs(key):
    """Return basis indices and unsplit detector rows in original shot order."""
    path, rec = _path(key, "public")
    with np.load(path, allow_pickle=False) as d:
        if set(d.files) != {"basis", "bits", "detectors"}:
            raise ValueError("Invalid public panel")
        b = d["basis"]
        v = d["bits"]
        n = rec["shots"]
        w = int(d["detectors"])
        if (
            w != rec["detectors"]
            or v.dtype != np.uint8
            or v.shape != (n, (w + 7) // 8)
            or b.shape != (n,)
            or not np.isin(b, [0, 1]).all()
        ):
            raise ValueError("Bad public input dimensions")
        return b, np.unpackbits(v, axis=1, count=w, bitorder="little")


def circuit(key, basis):
    if basis not in (0, 1):
        raise ValueError("Expected basis 0 for X or 1 for Z")
    return _path(key, "public", "_" + "XZ"[int(basis)] + ".stim")[0].read_text()


def _lo(x, n, a):
    return float(betaincinv(x, n - x + 1, a)) if x else 0.0


def _hi(x, n, a):
    return float(betainccinv(x + 1, n - x, a)) if x < n else 1.0


def contrast(a, b, tail):
    """Endpoint-wise exact splits for the relative gain from switching from A to B."""
    f = int(a.sum())
    x = int((a & ~b).sum())
    y = int((b & ~a).sum())
    if f == 0:
        return None, 1.0, x, y

    def odds(q):
        return q / (1.0 - q) if q < 1 else float("inf")

    lo = _lo(x, f, tail / 2) - odds(_hi(y, f + y, tail / 2))
    hi = _hi(x, f, tail / 2) - odds(_lo(y, f + y, tail / 2))
    return lo if np.isfinite(lo) else None, hi, x, y


def check_reference(data, n, bits, main):
    fields = {"y", DEFAULT, ALT, "ok0", "ok256", "mark0", "mark256"}
    if main:
        fields |= {"pool", "trigger", "retained"}
    if set(data) != fields:
        raise ValueError("Unexpected reference fields. Legacy data are incompatible.")
    integer(n, "shots")
    integer(bits, "logical bits", 1, 12)
    for k, a in data.items():
        if a.shape != (n,):
            raise ValueError("Reference shot order or size")
        if k in ("y", DEFAULT, ALT):
            labels(a, n, bits)
        elif a.dtype != np.bool_:
            raise ValueError("Expected boolean reference flags")
    validate(data)
    for name, ok, m in [(DEFAULT, "ok0", "mark0"), (ALT, "ok256", "mark256")]:
        if np.any(data[name][~data[ok]]):
            raise ValueError("Bad zero-frame fallback")
        if main and not np.array_equal(data[m], data["pool"] & (data[name] != data["y"])):
            raise ValueError("Bad binary marks")
    if main and (
        bits != 1
        or not np.array_equal(data["trigger"], data["retained"] | (data[DEFAULT] != data["y"]))
        or np.any(data["pool"] & ~data["trigger"])
    ):
        raise ValueError("Invalid donor pool")


def compare(data, pred, bits, tail, target=0.05, arm=None):
    """Use only the prespecified marking rule for each row. Inputs are validated on load."""
    probability(tail, "endpoint error")
    probability(target, "target")
    n = len(data["y"])
    pred = labels(pred, n, bits)
    if arm is not None and (arm not in (DEFAULT, ALT) or not np.array_equal(pred, data[arm])):
        raise ValueError("Public arm requires the original public frames")
    a = pred != data["y"]
    f = int(a.sum())
    ref = ALT if arm == DEFAULT else DEFAULT
    b = data[ref] != data["y"]
    gain_lo, gain_hi, x, y = contrast(a, b, tail)
    ref_mark = data["mark256" if ref == ALT else "mark0"]
    if "pool" in data:
        method = "pool"
        m = int((a & data["pool"]).sum())
    elif arm:
        method = "direct"
        m = int(evidence(data, pred, arm).sum())
    else:
        method = "paired"
        m = None
    if m is None:
        _, upper, ux, uy = contrast(a, ref_mark, tail)
    else:
        upper = _hi(f - m, f, tail)
        ux, uy = f - m, 0
    low = max(0.0, gain_lo or 0.0)
    verdict = (
        "inspect"
        if low > upper
        else "near_optimal"
        if upper < target
        else "achievable_gain"
        if low > target
        else "unresolved"
    )

    def one(t):
        return contrast(a, ref_mark, t)[1] if m is None else _hi(f - m, f, t)

    return dict(
        shots=n,
        failures=f,
        LER=f / n,
        LER_lo=_lo(f, n, tail),
        LER_hi=_hi(f, n, tail),
        comparator=ref,
        ref_failures=int(b.sum()),
        ref_marked=int(ref_mark.sum()),
        gain_a_only=x,
        gain_b_only=y,
        gain=(f - int(b.sum())) / f if f else None,
        gain_lo=gain_lo,
        gain_hi=gain_hi,
        method=method,
        candidate_marked=m,
        unmarked=f - m if m is not None else None,
        upper_a_only=ux,
        upper_b_only=uy,
        low=low,
        high=upper,
        conventional=1.0
        - _lo(m if m is not None else int(ref_mark.sum()), n, tail / 2) / _hi(f, n, tail / 2),
        upper_one_sided=one(2 * tail),
        floor_one_sided=_lo(int(ref_mark.sum()), n, 2 * tail),
        endpoint_alpha=tail,
        confidence=1 - 2 * tail,
        target=target,
        verdict=verdict,
    )


class Scorer:
    """Freeze candidate decisions before loading any private reference."""

    def __init__(self, key):
        path, rec = _path(key, "private")
        self.key = key
        self.bits = rec["bits"]
        with np.load(path, allow_pickle=False) as z:
            self._d = dict(z)
        if rec["part"] not in ("main", "breadth"):
            raise ValueError("Unknown campaign")
        check_reference(self._d, rec["shots"], self.bits, rec["part"] == "main")
        self.truth = self._d["y"]
        self.ref_wrong = self._d[DEFAULT] != self.truth
        self.ref_errors = int(self.ref_wrong.sum())
        self.ref_count = int(self._d["mark0"].sum())

    def demo(self):
        return self.reference(ALT)

    def reference(self, name, alpha=0.05, target=0.05):
        if name not in (DEFAULT, ALT):
            raise ValueError("Unknown public GF configuration")
        return compare(
            self._d, self._d[name], self.bits, probability(alpha, "alpha") / 2, target, name
        )

    def score(self, predictions, alpha=0.05, target=0.05):
        return compare(self._d, predictions, self.bits, probability(alpha, "alpha") / 2, target)


def from_counts(key, shots, failures, alpha=0.05):
    """Conservative bound from separately observed error and reference mark counts."""
    n = integer(shots, "shots")
    f = integer(failures, "failures", 0, n)
    a = probability(alpha, "alpha") / 2
    s = Scorer(key)
    p = _lo(s.ref_count, len(s.truth), a)
    return dict(upper_one_sided=max(0.0, 1 - p / _hi(f, n, a)), LER=f / n, confidence=1 - alpha)
