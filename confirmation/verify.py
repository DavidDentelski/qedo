"""Recompute the fresh results from packed, shot-level decisions. No decoder calls by default."""

import argparse
import csv
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np
from qec_audit.api import check_reference, compare
from run import (
    ALT,
    BP,
    CASES,
    CM,
    DEFAULT,
    FIELDS,
    HERE,
    MW,
    STUDY,
    TESS,
    ZERO,
    Decoders,
    active,
    batch,
    freeze,
    inputs,
    model,
    plan,
    sha,
)
from scipy.stats import beta


def check_plan():
    main = {
        r["key"]: r for r in csv.DictReader((STUDY / "plans/main.csv").read_text().splitlines())
    }
    assert set(main) == set(CASES) and len(CASES) == 18
    assert len(set(r["seed"] for r in CASES.values())) == 18
    assert sum(r["shots"] for r in CASES.values()) == 6130000
    assert sum(len(active(k)) for k in CASES) == 108
    assert plan["primary_tail"] == 0.05 / 216 and plan["archive_tail"] == 0.05 / 320
    assert plan["target"] == 0.05 and plan["audit_width"] == 8192
    assert plan["donors"] == [DEFAULT, TESS, BP, MW, CM] and plan["held_out"] == [
        ALT,
        ZERO,
    ]
    assert plan["gf_commit"] == "d4d8247950ac851d0dce6bf5e6fb6a2a89948f81"
    for k, r in CASES.items():
        assert r["shots"] == int(main[k]["shots"]) and r["batch"] == int(main[k]["batch"])
        assert r["bases"] == ("Z" if k.startswith("c") else "XZ")
        assert int(r["seed"], 16) > 2**32 and len(r["seed"]) == 32
        for b in r["bases"]:
            f = k + "_" + b + ".stim"
            assert sha((STUDY / "circuits" / f).read_bytes()) == plan["circuits"][f]
    return main


def read(dest, k, smoke):
    r = CASES[k]
    n = r["batch"] if smoke else r["shots"]
    with np.load(dest / "raw" / (k + ".npz"), allow_pickle=False) as z:
        assert set(z.files) == {"bits", "inputs"}
        packed, h = z["bits"], z["inputs"]
    assert packed.dtype == h.dtype == np.uint8 and h.shape == (n // r["batch"], 32)
    assert packed.shape == (n, (len(FIELDS) + 7) // 8)
    u = np.unpackbits(packed, axis=1, bitorder="little")
    assert not u[:, len(FIELDS) :].any()
    x = {name: u[:, i].astype(bool) for i, name in enumerate(FIELDS)}
    if len(r["bases"]) == 1:
        assert x["basis"].all() and not (x[MW] | x[CM]).any()
    y = x["y"]
    retained = np.logical_or.reduce(
        [x[name] != y for name in active(k) if name in (TESS, BP, MW, CM)]
    )
    assert np.array_equal(x["trigger"], retained | (x[DEFAULT] != y))
    assert not ((x["primary"] | x["regional"] | x["pool"]) & ~x["trigger"]).any()
    assert not (x["primary"] & (~x["pool"] | x["regional"])).any()
    assert not (x["pool"] & ~(x["primary"] | x["regional"])).any()
    a = {key: x[key] for key in ("y", DEFAULT, ALT, "ok0", "ok256", "pool", "trigger")}
    a.update(
        mark0=x["pool"] & (x[DEFAULT] != y),
        mark256=x["pool"] & (x[ALT] != y),
        retained=retained,
    )
    check_reference(a, n, 1, True)
    return x, a, h, packed


def select_batches(key, count, sample, seed):
    """Rank batch IDs independently per setting, without replacement."""
    if not 1 <= sample <= count:
        raise ValueError("Sample size exceeds the number of batches")

    def rank(j):
        return sha(f"{seed}:{key}:{j}".encode("ascii"))

    return sorted(sorted(range(count), key=rank)[:sample])


def check_inputs(task):
    dest, k, smoke, selected = task
    x, _, h, packed = read(dest, k, smoke)
    models = {b: model(k, b) for b in CASES[k]["bases"]}
    tools = {}
    n = CASES[k]["batch"]
    try:
        for j, expected in enumerate(h):
            parts, digest = inputs(k, j, models, smoke)
            assert digest == expected.tobytes(), (k, j, "input digest")
            for b, ids, e, s, y, u in parts:
                ix = j * n + ids
                assert np.all(x["basis"][ix] == (b == "Z")) and np.array_equal(y, x["y"][ix])
        if selected:
            for b, m in models.items():
                tools[b] = Decoders(m, b, k)
            for j in selected:
                a, d = batch(k, j, models, tools, smoke)
                assert np.array_equal(d, h[j]) and np.array_equal(
                    a, packed[j * n : (j + 1) * n]
                ), (k, j, "batch differs")
    finally:
        for p in tools.values():
            p.gf.close()
        for m in models.values():
            m.close()
    return len(h)


def score(k, x, a):
    n = len(x["y"])
    nt = int(x["trigger"].sum())
    for name in active(k):
        arm = name if name in (DEFAULT, ALT) else None
        q = compare(a, x[name], 1, plan["primary_tail"], arm=arm)
        orig = compare(a, x[name], 1, plan["archive_tail"], arm=arm)
        failed = x[name] != x["y"]
        f = int(failed.sum())
        m = int((x["pool"] & failed).sum())
        assert (q["shots"], q["failures"], q["candidate_marked"], q["unmarked"]) == (
            n,
            f,
            m,
            f - m,
        )
        for result in (q, orig):
            t = result["endpoint_alpha"]
            exact = beta.isf(t, f - m + 1, m) if m else 1.0
            separate = 1 - (beta.ppf(t / 2, m, n - m + 1) if m else 0.0) / (
                beta.isf(t / 2, f + 1, n - f) if f < n else 1.0
            )
            assert math.isclose(exact, result["high"], abs_tol=1e-12)
            assert math.isclose(separate, result["conventional"], abs_tol=1e-12)
        flags = {
            "GF-default": int((~x["ok0"]).sum()),
            "GF256": int((~x["ok256"]).sum()),
        }
        yield dict(
            key=k,
            decoder=name,
            **q,
            nonconverged=flags.get(name),
            triggers=nt,
            pool_marks=int(x["pool"].sum()),
            archive_tail=orig["endpoint_alpha"],
            archive_high=orig["high"],
            archive_conventional=orig["conventional"],
        )


def table(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue()


def summary(rows, main):
    out = [
        "# Fresh confirmation on 18 settings",
        "",
        "Both public Guided Frontier configurations and the comparison decoders used the same 6,130,000 new trials. The nine surface-code settings have circuit distance 5. The nine XYZ color-code settings have circuit distance 3. Both have nominal distance 5.",
        "",
        "## How often was the possible relative improvement below 5%?",
        "",
        "The primary analysis allocates a total error budget of 5% across two improvement endpoints for each of 108 rows. The separate binomial calculation is a diagnostic on the same failures and marks. The last column repeats the paired calculation with the archived study’s stricter endpoint budget.",
        "",
        "| Decoder | Median paired upper | Median separate upper | Paired below 5% | Separate below 5% | Paired below 5% at archived allocation |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in (DEFAULT, ALT):
        rs = [r for r in rows if r["decoder"] == name]
        assert len(rs) == 18

        def wins(field):
            return sum(r[field] < 0.05 for r in rs)

        mp = median(r["high"] for r in rs)
        ms = median(r["conventional"] for r in rs)
        out.append(
            f"| {name} | {mp:.2%} | {ms:.2%} | {wins('high')}/18 | {wins('conventional')}/18 | {wins('archive_high')}/18 |"
        )
    out += [
        "",
        "## All public GF settings",
        "",
        "LER is the observed block error rate. Upper is the upper confidence limit on its possible relative reduction under the fixed model. A wide limit leaves room for uncertainty.",
        "",
        "| Code | Noise | Physical rate | Shots | Default LER | Default upper | GF256 LER | GF256 upper |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    by = {(r["key"], r["decoder"]): r for r in rows}
    for k, r in main.items():
        d, g = by[k, DEFAULT], by[k, ALT]
        out.append(
            f"| {r['code']} | {r['noise']} | {float(r['p']):.1%} | {d['shots']:,} | {d['LER']:.3%} | {d['high']:.2%} | {g['LER']:.3%} | {g['high']:.2%} |"
        )
    out += ["", "## Checks and limitations", ""]
    for name in (DEFAULT, ALT):
        v = [r for r in rows if r["decoder"] == name]
        out.append(
            f"- {name} had {sum(r['failures'] for r in v):,} failures, {sum(r['unmarked'] for r in v):,} unmarked failures and {sum(r['nonconverged'] for r in v):,} nonconverged predictions."
        )
    out += [
        "",
        "The result concerns these circuits, noise models and decoder inputs. The sample uses independent seeds on the original main grid. Larger distances and BB72 are outside this confirmation.",
        "",
        "[All 108 rows](intervals.csv) · [Protocol and verification](README.md) · [Shot-level outputs](raw/)",
        "",
    ]
    return "\n".join(out)


def verify_files(dest):
    allowed = {"raw/" + k + ".npz" for k in CASES} | {"run.json"}
    manifest = {}
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        digest, key = line.split("  ", 1)
        assert key in allowed and key not in manifest
        manifest[key] = digest
        assert sha((dest / key).read_bytes()) == digest, key
    assert set(manifest) == allowed


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=HERE,
        help="Directory containing run.json and raw/",
    )
    p.add_argument(
        "--inputs", action="store_true", help="Regenerate and verify every input batch"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--spot",
        action="store_true",
        help="Also decode and audit the first batch of every setting",
    )
    mode.add_argument(
        "--sample", type=int, help="Random batches per setting, without replacement"
    )
    p.add_argument("--sample-seed", type=int, help="Verifier's integer seed for --sample")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="Check a separate smoke run only")
    p.add_argument(
        "--write",
        type=Path,
        help="Write tables to a new directory instead of checking them",
    )
    args = p.parse_args()
    if (args.sample is None) != (args.sample_seed is None):
        p.error("Supply --sample and --sample-seed together")
    selected = {k: [0] if args.spot else [] for k in CASES}
    if args.sample is not None:
        sizes = {k: 1 if args.smoke else r["shots"] // r["batch"] for k, r in CASES.items()}
        if not 1 <= args.sample <= min(sizes.values()):
            p.error(f"--sample must be between 1 and {min(sizes.values())}")
        selected = {
            k: select_batches(k, n, args.sample, args.sample_seed) for k, n in sizes.items()
        }
        print("Selected batches (zero-based)", json.dumps(selected, sort_keys=True), flush=True)
    assert 1 <= args.workers <= 192
    dest = args.raw_dir.resolve()
    main_grid = check_plan()
    meta = json.loads((dest / "run.json").read_bytes())
    assert meta["fingerprint"] == freeze() and meta["mode"] == (
        "smoke" if args.smoke else "run"
    )
    assert (
        meta["public"]["commit"] == plan["gf_commit"] and meta["public"]["version"] == "1.0.0"
    )
    assert not (set(meta["public"]) & {"path", "executable"})
    if (dest / "SHA256SUMS").exists():
        verify_files(dest)
    elif dest == HERE:
        raise RuntimeError("Missing published digests")
    assert {p.stem for p in (dest / "raw").glob("*.npz")} == set(CASES)
    rows = []
    for k in CASES:
        x, a, _, _ = read(dest, k, args.smoke)
        rows.extend(score(k, x, a))
    assert len(rows) == 108
    if args.inputs or any(selected.values()):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            counts = list(
                pool.map(check_inputs, [(dest, k, args.smoke, selected[k]) for k in CASES])
            )
        assert sum(counts) == (18 if args.smoke else 21940)
        print(
            "Verified input batches",
            sum(counts),
            "batches re-decoded",
            sum(map(len, selected.values())),
        )
    if args.smoke:
        print("Smoke checks passed. No study tables generated.")
        return
    output = {"intervals.csv": table(rows), "RESULTS.md": summary(rows, main_grid)}
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        for name, content in output.items():
            (args.write / name).write_text(content, encoding="utf8")
    else:
        for name, content in output.items():
            assert (HERE / name).read_text(encoding="utf8") == content, name + " differs"
    print("Verified 6,130,000 fresh shots, 18 settings and 108 decoder rows.")


if __name__ == "__main__":
    main()
