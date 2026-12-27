"""95% intervals on the optimal logical error rate R* (Table I, tab:rstar), and the
joint headroom interval of correlated matching at d = 7 quoted in the text.

Lower limit on R*: one-sided 97.5% Clopper-Pearson limit on the fraction of shots that
end in a marked GF256 failure (P(marked) <= R*). Upper limit: the same limit on GF256's
error rate (R* <= R). Shot sets end at the 300th GF256 failure, which keeps both valid
(see STOP in collect.py).

Joint interval, from 1 - r <= H <= 1 - (1 - U) r with r = R_GF256/R and U the GF256
ceiling: r = P(GF256 fails | R fails) + P(only GF256 fails)/P(R fails). Both terms are
limited on both sides and U from above, five limits at 99% each.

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


def joint(gf, r, a=0.01):
    both, only_gf, fails = int(r["both"]), int(r["only_gf256"]), int(r["failures"])
    odds = lambda q: q / (1 - q)
    hi = upper(both, fails, a) + odds(upper(only_gf, fails + only_gf, a))
    lo = lower(both, fails, a) + odds(lower(only_gf, fails + only_gf, a))
    F = int(gf["failures"])
    u = upper(F - int(gf["marked_131072"]), F, a)
    return 1 - hi, 1 - (1 - u) * lo


def main():
    rows = list(csv.DictReader(open(HERE / "ladder.csv", newline="")))
    out = []
    for r in rows:
        if r["decoder"] != "GF256":
            continue
        n, marked, fails = int(r["shots"]), int(r["marked_131072"]), int(r["failures"])
        out.append(dict(setting=r["setting"], code=r["code"], distance=r["distance"], p=r["p"], shots=n,
                        marked=marked, failures=fails, rstar_lo=lower(marked, n, A), rstar_hi=upper(fails, n, A)))
    with open(HERE / "rstar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['setting']:11s} {r['shots']:8d} {r['marked']:4d} {r['failures']:4d} "
              f"{r['rstar_lo']:.3e} {r['rstar_hi']:.3e}")
    by = {r["decoder"]: r for r in rows if r["setting"] == "surface_d7"}
    lo, hi = joint(by["GF256"], by["correlated matching"])
    print(f"correlated matching, d = 7, joint 95%: {100 * lo:.1f}% to {100 * hi:.1f}%")


if __name__ == "__main__":
    main()
