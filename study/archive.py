"""Read-only adapter for the 29 completed settings. No decoder imports."""

import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent
ORIGINAL = "127a1f7f553ac1aad7ea731fd780f79cb59e6e650b806ceb66469f4533d0b55d"
MAIN = "99c9b7392367d3d2cdf4d8b5693e95145503caa51d34e96b2bfdccc5efac50e5"
DONORS = ("Tesseract", "BP_OSD", "MWPM", "Correlated")
NAMES = ("GF-default", "GF256")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(p, rows):
    rows = list(rows)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def plans():
    result = {}
    for part in ("main", "breadth"):
        for r in read(STUDY / "plans" / (part + ".csv")):
            k = r["key"]
            check(k not in result and not k.startswith("gr_"), k)
            non = (
                [d for d in r.get("decoders", "").split() if d not in NAMES]
                if part == "breadth"
                else ["Tesseract", "BP_OSD"]
                + (["MWPM", "Correlated"] if k.startswith("s") else [])
                + ["BP0"]
            )
            result[k] = dict(
                key=k,
                part=part,
                n=int(r["shots"]),
                seed_sha256=r["seed_sha256"],
                batch=int(r["batch"]),
                non=non,
                bases="Z" if k.startswith("c") else "XZ",
            )
    check(
        len(result) == 29
        and sum(x["n"] for x in result.values()) == 6438000
        and sum(len(x["non"]) + 2 for x in result.values()) == 160,
        "unexpected grid",
    )
    return result


def batches(s):
    return range(math.ceil(s["n"] / s["batch"]))


def raw(root, s, j):
    k = s["key"]
    main = s["part"] == "main"
    data = (root / s["part"] / k / f"{j:06d}.json").read_bytes()
    r = json.loads(data)
    n = min(s["batch"], s["n"] - j * s["batch"])
    check(
        (
            r["k"],
            r["j"],
            hashlib.sha256(str(r["seed"]).encode()).hexdigest(),
            r["version"],
            r["n"],
        )
        == (k, j, s["seed_sha256"], MAIN if main else ORIGINAL, n),
        f"{k}/{j} identity",
    )
    if main:
        z = {
            a: np.unpackbits(
                np.frombuffer(bytes.fromhex(b), np.uint8), count=n, bitorder="little"
            )
            for a, b in r["bits"].items()
        }
    else:
        z = {a: np.array(b) for a, b in r["arr"].items()}
    keys = {"GF", "basis", "C", "y", *s["non"]}
    if main:
        keys.add("GF256")
    if k.startswith("bb_"):
        keys.add("Split")
    check(set(z) == keys and all(t.shape == (n,) for t in z.values()), f"{k}/{j} fields")
    return r, z, hashlib.sha256(data).hexdigest()


def witnesses(s, j, r, z):
    k = s["key"]
    n = r["n"]
    main = s["part"] == "main"
    y = z["y"]
    basis = z["basis"]
    check(np.isin(basis, [0, 1] if s["bases"] == "XZ" else [1]).all(), k + " basis")
    check(np.isin(z["C"], [0, 1]).all(), k + " bits")
    # The old GF field is used only to validate historical trigger provenance.
    stable = np.zeros(n, bool)
    if main:
        for a in s["non"]:
            if a in DONORS:
                stable |= z[a] != y
    original = stable | (z["GF"] != y)
    idx = {}
    for a in r["fail"]:
        i = a["index"] - s["batch"] * j
        check(
            0 <= i < n
            and i not in idx
            and a["basis"] == "XZ"[basis[i]]
            and a["y"] == y[i]
            and a["g"] == (1 - y[i] if main else z["GF"][i])
            and a["count"] == z["C"][i]
            and 0 <= a["u"] < 1,
            f"{k}/{j}: corrupt trace {i}",
        )
        check(
            a["count"] == (a["extra"]["count"] if "extra" in a else int(a["q"] > a["u"])),
            f"{k}/{j}: corrupt mark {i}",
        )
        idx[i] = a
    check(
        set(idx) == set(np.flatnonzero(original)) and not np.any(z["C"][~original]),
        f"{k}/{j}: lost provenance",
    )
    return stable, idx


def inventory(root, out):
    check(
        not out.resolve().is_relative_to(root.resolve()),
        "Inventory must be outside the archive",
    )
    src = json.loads((root / "manifest.json").read_bytes())
    check(src["source"] == ORIGINAL and src["smoke"] is False, "wrong confirmation manifest")
    ledger = {(r["key"], r["decoder"]): r for r in read(root / "all_decoders.csv")}
    rows = []
    hashes = {}
    for k, s in plans().items():
        main = s["part"] == "main"
        t = Counter()
        cost = Counter()
        hashes[k] = []
        for j in batches(s):
            r, z, h = raw(root, s, j)
            hashes[k].append(h)
            stable, w = witnesses(s, j, r, z)
            t["draws"] += r["n"]
            t["traces"] += len(w)
            t["marks"] += int(z["C"].sum())
            t["stable"] += int(stable.sum())
            t["stable_marks"] += int(z["C"][stable].sum())
            for a in s["non"]:
                t[a] += int(np.count_nonzero(z[a] != z["y"]))
            t["old_missing"] += r["missing"] if main else r["flags"].get("Split", 0)
            cost.update(r["cpu"])
        for a in s["non"]:
            row = ledger[k, a]
            check(
                (int(row["draws"]), int(row["failures"])) == (t["draws"], t[a]),
                f"ledger {k} {a}",
            )
        if main:
            data = root / "main/reusable/public" / (k + ".npz")
            with np.load(data, allow_pickle=False) as q:
                check(len(q["basis"]) == len(q["bits"]) == s["n"], k + " panel")
        rows.append(
            dict(
                key=k,
                campaign=s["part"],
                batches=len(hashes[k]),
                draws=t["draws"],
                other_rows=len(s["non"]),
                other_predictions=s["n"] * len(s["non"]),
                old_traces=t["traces"],
                old_marks=t["marks"],
                stable_traces=t["stable"],
                stable_marks=t["stable_marks"],
                old_only=t["traces"] - t["stable"],
                comparison="GF256" if main else "Split" if k.startswith("bb_") else "",
                old_nonconverged=t["old_missing"],
                prior_audit_s=cost["audit"],
                prior_gf256_s=cost["GF256"],
            )
        )
        print(k, len(hashes[k]), t["stable"], t["traces"], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    table(out / "inventory.csv", rows)
    (out / "checkpoints.json").write_text(json.dumps(hashes, indent=1))
    for part in ("main", "breadth"):
        print(
            part,
            {
                a: sum(r[a] for r in rows if r["campaign"] == part)
                for a in rows[0]
                if a not in ("key", "campaign", "comparison")
            },
        )


if __name__ == "__main__":
    import sys

    inventory(Path(sys.argv[1]), Path(sys.argv[2]))
