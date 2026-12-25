"""Certified 95% intervals on the optimal logical error rate R* (Table I, tab:rstar).

Lower limit: one-sided 97.5% Clopper-Pearson limit on the fraction of shots
that end in a marked GF256 failure (P(marked) <= R*), at the main audit width.
Upper limit: the lowest one-sided Clopper-Pearson limit on a decoder's error
rate (R* <= R_d for every decoder d), at 97.5% divided among the decoders.
Rotated surface code d = 9 uses the separate GF256 shot set, as in Fig. 1.

Reads ladder.csv, writes rstar.csv.
"""
import csv
from pathlib import Path

from scipy.stats import beta

HERE = Path(__file__).resolve().parent
A = 0.025


def lower(k, n, a):
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def upper(k, n, a):
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))


def main():
    rows = list(csv.DictReader(open(HERE / "ladder.csv", newline="")))
    sets = {}
    for r in rows:
        sets.setdefault((r["setting"], r["shot_set"]), []).append(r)
    skip = {("surface_d9", "ladder")}  # d = 9 uses ladder_d9_large
    out = []
    for key, rs in sets.items():
        if key in skip:
            continue
        n = int(rs[0]["shots"])
        gf = next(r for r in rs if r["decoder"] == "GF256")
        marked = int(gf["marked_131072"] or gf["marked_8192"])
        best = min(rs, key=lambda r: int(r["failures"]))
        out.append(dict(
            setting=key[0], code=gf["code"], distance=gf["distance"], p=gf["p"],
            shots=n, marked=marked, best_decoder=best["decoder"],
            best_failures=int(best["failures"]),
            rstar_lo=lower(marked, n, A),
            rstar_hi=min(upper(int(r["failures"]), n, A / len(rs)) for r in rs),
        ))
    with open(HERE / "rstar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['setting']:11s} {r['shots']:8d} {r['marked']:4d} "
              f"{r['best_failures']:4d} {r['best_decoder']:9s} "
              f"{r['rstar_lo']:.3e} {r['rstar_hi']:.3e}")


if __name__ == "__main__":
    main()
