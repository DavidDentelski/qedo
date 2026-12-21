"""Estimate CPU time from paired preflight batches. Does not run any decoder."""

import json
import sys
from pathlib import Path

from archive import check, read, table


def forecast(inv, pilot, out):
    rows = []
    for v in read(inv / "inventory.csv"):
        k = v["key"]
        main = v["campaign"] == "main"
        q = json.loads((pilot / (k + ".json")).read_bytes())
        a = q["data"]

        def total(field):
            return sum(b[field] for b in a)

        n = total("n")
        N = int(v["draws"])
        f = N / n / 3600
        check(len(a) == 2 and all(r["key"] == k for r in a), k)
        historical = float(v["prior_audit_s"]) / 3600
        events = sum(sum(b["failures"]) - b["joint_wrong"] for b in a)
        r = dict(
            key=k,
            group="main" if main else "BB72" if k.startswith("bb_") else "other",
            shots=N,
            sampled=n,
            matched_inputs=n if v["comparison"] else 0,
            mismatch=sum(len(b["frame_diff"] or []) for b in a),
            nc_delta=sum(abs(b["nc_delta"] or 0) for b in a),
            nonconverged=total("nc0") + total("nc256"),
            audit_checks=total("audit_checks"),
            new_triggers=total("new_triggers") if main else events,
            prep_h=total("prep_s") * f,
            gf_h=total("gf_s") * f,
            gf256_h=total("gf256_s") * f,
            old_audit_h=historical,
            old_gf256_h=float(v["prior_gf256_s"]) / 3600,
            audit_proxy_h=historical
            * (int(v["old_only"]) / int(v["old_traces"]) if main else 1.0),
            pilot_audit_h=historical
            * (total("new_triggers") if main else events)
            * N
            / n
            / int(v["old_traces"]),
            rss_mb=round(
                (q["eval_rss"] + max(b["predictor_rss_kib"] for b in a) * len(q["models"]))
                / 1024
            ),
        )
        rows.append(r)
    table(out / "budget.csv", rows)
    for g in ["main", "other", "BB72", "all"]:
        t = [r for r in rows if g in ("all", r["group"])]
        print(g, {k: round(sum(a[k] for a in t), 3) for k in list(t[0])[2:-1]})
    for r in rows:
        print(
            r["key"],
            r["sampled"],
            r["new_triggers"],
            *[
                round(r[k], 2)
                for k in ("gf_h", "gf256_h", "old_gf256_h", "pilot_audit_h", "rss_mb")
            ],
        )


if __name__ == "__main__":
    forecast(*map(Path, sys.argv[1:]))
