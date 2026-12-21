"""Rebuild the report from checksummed public predictions. No prediction or sampling here."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from archive import STUDY, NAMES, DONORS, batches, check, plans, raw, sha, table
from run import SMOKE, SCHEMA, digest, unpack, validate, write
from qec_audit.api import SCHEMA as REF_SCHEMA, check_reference, compare
from qec_audit.public import PIN


def collect(root, run, k, s, ids, run_id, tail, dest, hashes):
    arrays = defaultdict(list)
    perf = Counter()
    costs = Counter()
    nc = Counter()
    old = None
    mismatches = []
    bad_nc = []
    for j in ids:
        rec, z, h = raw(root, s, j)
        check(h == hashes[j], "Source changed")
        obj = validate(run / k / f"{j:06d}.json", run_id, k, j, h)
        n = rec["n"]
        check(n == obj["n"], "Batch size changed")
        b = obj["observables"]
        d = obj["detectors"]
        y = z["y"]
        frames = np.frombuffer(bytes.fromhex(obj["frames"]), "<u2").reshape(2, n)
        ok = unpack(obj["converged"], 2 * n).reshape(2, n)
        for a in ["y", "basis", *s["non"]]:
            arrays[a].append(z[a])
        for arm, name in enumerate(NAMES):
            arrays[name].append(frames[arm])
        arrays["bits"].append(
            np.frombuffer(bytes.fromhex(obj["syndrome"]), np.uint8).reshape(n, (d + 7) // 8)
        )
        arrays["ok0"].append(ok[0])
        arrays["ok256"].append(ok[1])
        evid = {a: unpack(v, n) for a, v in obj["evidence"].items()}
        for a, v in evid.items():
            arrays[a].append(v)
        if s["part"] == "main":
            stable = np.logical_or.reduce([z[a] != y for a in s["non"] if a in DONORS])
            check(
                np.array_equal(stable, evid["retained"])
                and np.array_equal(evid["pool"][stable], z["C"][stable]),
                "Retained marks",
            )
            expected = {
                (i, int(frames[0, i])) for i in np.flatnonzero(~stable & (frames[0] != y))
            }
            perf["reused_traces"] += int(stable.sum())
            perf["reused_marks"] += int(evid["pool"][stable].sum())
        else:
            expected = {(i, int(g[i])) for g in frames for i in np.flatnonzero(g != y)}
        actual = {(i, g): m for i, g, m, _ in obj["audits"]}
        check(
            actual.keys() == expected and len(actual) == len(obj["audits"]),
            "Missing direct evidence",
        )
        for (i, g), m in actual.items():
            for arm, name in enumerate(("mark0", "mark256")):
                if frames[arm, i] == g:
                    check(evid[name][i] == m, "Direct mark mismatch")
        perf["new_audits"] += len(actual)
        for a in ("prep_s", "audit_s", "evaluator_s", "gf_s", "gf256_s"):
            perf[a] += obj[a]
        for a in s["non"]:
            if a in rec["cpu"]:
                costs[a] += rec["cpu"][a]
            if a in rec.get("flags", {}):
                nc[a] += rec["flags"][a]
        old = obj["compare"]
        if old:
            arm = int(old == "GF256")
            diff = (np.flatnonzero(frames[arm] != z[old]) + s["batch"] * j).tolist()
            check(diff == obj["frame_diff"], "Archived comparison mismatch")
            mismatches.extend(diff)
            delta = int((~ok[arm]).sum()) - obj["old_nc"]
            check(delta == obj["nc_delta"], "Nonconvergence comparison")
            if delta:
                bad_nc.append([j, delta])
            perf["compared"] += n
            perf["archived_nonconverged"] += obj["old_nc"]
    a = {key: np.concatenate(vals) for key, vals in arrays.items()}
    n = len(a["y"])
    basis = a.pop("basis")
    packed = a.pop("bits")
    other = {name: a.pop(name) for name in s["non"]}
    check_reference(a, n, b, s["part"] == "main")
    paths = []
    for basis_name in s["bases"]:
        source = STUDY / "circuits" / f"{k}_{basis_name}.stim"
        check(
            sha(source)
            == json.loads((STUDY / "plans/circuits.json").read_bytes())[source.name],
            "Circuit mismatch",
        )
        p = dest / "public" / source.name
        shutil.copyfile(source, p)
        paths.append(p)
    for area, fields in [
        ("public", dict(basis=basis, bits=packed, detectors=d)),
        ("private", a),
        ("other", other),
    ]:
        p = dest / area / f"{k}.npz"
        np.savez_compressed(p, **fields)
        paths.append(p)
    entry = dict(
        shots=n,
        bits=b,
        detectors=d,
        part=s["part"],
        files={p.relative_to(dest).as_posix(): sha(p) for p in paths},
    )
    costs.update({"GF-default": perf["gf_s"], "GF256": perf["gf256_s"]})
    nc.update({"GF-default": int((~a["ok0"]).sum()), "GF256": int((~a["ok256"]).sum())})
    rows = []
    for name in (*NAMES, *s["non"]):
        public = name in NAMES
        scores = compare(
            a, a[name] if public else other[name], b, tail, arm=name if public else None
        )
        rows.append(
            dict(
                key=k,
                campaign=s["part"],
                decoder=name,
                **scores,
                nonconverged=nc.get(name),
                decoder_cpu_s=costs.get(name),
                timing_source="replay" if public else "archive",
            )
        )
    summary = dict(
        key=k,
        draws=n,
        archived_arm=old,
        compared=perf["compared"],
        frame_mismatches=len(mismatches) if old else None,
        archived_nonconverged=perf["archived_nonconverged"] if old else None,
        nc_batches_changed=len(bad_nc) if old else None,
        **{
            f: perf[f]
            for f in (
                "new_audits",
                "reused_traces",
                "reused_marks",
                "gf_s",
                "gf256_s",
                "prep_s",
                "audit_s",
                "evaluator_s",
            )
        },
    )
    return entry, rows, summary, dict(frame_indices=mismatches, nc_batch_deltas=bad_nc)


def figures(dest, rows, mode):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    active = [r for r in rows if r["decoder"] in NAMES]
    tag = "Smoke test only" if mode == "smoke" else "Reanalysis"
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for i, (name, color) in enumerate(zip(NAMES, ["#146965", "#b65126"], strict=True)):
        subset = [r for r in active if r["decoder"] == name and r["campaign"] == "main"]
        for j, r in enumerate(subset):
            ax.plot(
                [0, 1],
                [r["conventional"], r["high"]],
                color=color,
                marker="o",
                alpha=0.65,
                linewidth=1.2,
                label=name if j == 0 else None,
            )
    ax.axhline(0.05, ls="--", color="#50545b", label="5% target")
    ax.set_xticks([0, 1], ["Separate binomial limits", "Paired audit"])
    ax.set_xlim(-0.15, 1.15)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(tag + " · Main settings on the same trials", loc="left")
    ax.set_ylabel("Upper limit on relative improvement")
    ax.legend(frameon=False)
    fig.savefig(dest / "paired-vs-separate.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, max(4, len(active) * 0.25)), layout="constrained")
    y = np.arange(len(active))
    ax.hlines(y, [r["low"] for r in active], [r["high"] for r in active], lw=2, color="#327e86")
    ax.scatter([r["high"] for r in active], y, s=14, color="#164958")
    ax.axvline(0.05, ls="--", color="#b65126", label="5% target")
    ax.set_yticks(y, [r["key"] + "   " + r["decoder"] for r in active], fontsize=8)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(tag + " · Remaining relative improvement", loc="left")
    ax.legend(frameon=False)
    fig.savefig(dest / "intervals.png", dpi=180)
    plt.close(fig)


def report(root, inv, run, out):
    plan = json.loads((run / "manifest.json").read_bytes())
    run_id = digest(plan)
    check(
        plan["schema"] == SCHEMA
        and plan["mode"] in ("smoke", "reanalysis")
        and (run / "COMPLETE").read_text() == run_id,
        "Unverified replay",
    )
    check(
        plan["predictor"]["commit"] == PIN["commit"]
        and plan["source"] == sha(root / "manifest.json")
        and plan["checkpoints_sha256"] == sha(inv / "checkpoints.json"),
        "Identity mismatch",
    )
    hashes = json.loads((inv / "checkpoints.json").read_bytes())
    smoke = plan["mode"] == "smoke"
    specs = plans()
    check(plan["grid"] == (SMOKE if smoke else specs), "Unexpected grid")
    tail = 0.05 / (2 * sum(2 + len(s["non"]) for s in specs.values()))
    check(plan["tail"] == tail, "Confidence allocation changed")
    check(
        not out.exists() and not out.is_relative_to(root) and not out.is_relative_to(run),
        "Use a new, separate output directory",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "report"
        dest.mkdir(mode=0o700)
        for folder in ("public", "private", "other"):
            (dest / folder).mkdir()
        catalog = {}
        rows = []
        totals = []
        diff = {}
        for k in plan["grid"]:
            s = specs[k]
            ids = SMOKE[k] if smoke else batches(s)
            catalog[k], local, total, diff[k] = collect(
                root, run, k, s, ids, run_id, tail, dest, hashes[k]
            )
            if not smoke:
                check(total["draws"] == s["n"], "Incomplete setting")
            rows.extend(dict(mode=plan["mode"], **r) for r in local)
            totals.append(total)
        if not smoke:
            check(len(rows) == 160, "Incorrect family size")
        table(dest / "intervals.csv", rows)
        table(dest / "timing-and-comparisons.csv", totals)
        write(dest / "differences.json", diff)
        write(
            dest / "references.json",
            dict(
                schema=REF_SCHEMA,
                mode=plan["mode"],
                commit=PIN["commit"],
                run_id=run_id,
                cases=catalog,
            ),
        )
        shutil.copyfile(run / "manifest.json", dest / "run.json")
        figures(dest, rows, plan["mode"])
        write(
            dest / "checksums.json",
            {str(p.relative_to(dest)): sha(p) for p in dest.rglob("*") if p.is_file()},
        )
        dest.rename(out)
    print(plan["mode"], len(rows), "rows", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inventory", "run", "output"):
        p.add_argument(name, type=lambda x: Path(x).resolve())
    opt = p.parse_args()
    os.umask(0o077)
    report(opt.archive, opt.inventory, opt.run, opt.output)
