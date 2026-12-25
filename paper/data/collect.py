"""Collect every number the paper uses into small CSV files in this folder.

Runs in WSL with the QEDO 0.5 environment (numpy, scipy):
    python -I collect.py ROOT OUT
ROOT is the local results folder (qec-audit-29-8c4c0bdc), OUT this data folder.
Reads only public outputs: decoder predictions, true sectors, audit marks and the
campaign's public tables. No seed or private fault file is read or written.

Outputs
  ladder.csv    distance ladder at p = 0.3%: per setting and decoder, failures,
                marks at audit width 8,192 and 131,072, ceilings, and the floor
                1 - R_GF256/R on identical shots with a one-sided 95% limit.
  campaign.csv  long campaign: the 172 rows of intervals.csv plus code sizes.
  width.csv     archived confirmation settings, GF256 at widths 8,192 and 131,072.
  toric.csv     blind toric test (copied numbers from the repository).
"""
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LAD = ROOT / "timing-20261222/ladder"
L131 = ROOT / "overnight-20261222/ladder131-out"
NEWD9 = ROOT / "overnight-20261222/ladder-d9/surface_d9"
TESS = ROOT / "overnight-20261222/tesseract-color-long"  # long-beam Tesseract predictions on the colour ladder
TESS_D9_TIMING = ROOT / "aws-tess/results/out/timing.json"  # d = 9 Tesseract timing (AWS run)
HGP = ROOT / "hgp65"  # local folder of the HGP65 run: HGP65 at p = 0.1%, run like the ladder (prepare, re-audit, BP+OSD)
CAMP = ROOT / "aws-v05/results/study"
WIDTH = ROOT / "overnight-20261222/width-summary.txt"
A = 0.05


def upper(u, f):
    return 1.0 if f == 0 or u >= f else float(beta.ppf(1 - A, u + 1, f - u))


def floor(both, x_only, g_only):
    """1 - F_g/F_x and a one-sided 95% lower limit (conditional on discordant pairs)."""
    fx, fg = both + x_only, both + g_only
    if fx == 0:
        return None, None
    d = x_only + g_only
    th = 1.0 if g_only >= d else float(beta.ppf(1 - A, g_only + 1, d - g_only))
    c = th * d
    return 1 - fg / fx, 1 - (both + c) / (both + d - c)


def marks(path):
    return {a["shot"]: a["mark"] for a in json.loads(Path(path).read_text())["audits"]}


def ladder():
    rows = []
    sets = [(LAD, L131)] + ([(HGP / "ladder", HGP / "ladder131")] if (HGP / "ladder/ladder_summary.json").exists() else [])
    todo = []
    for base, wdir in sets:
        s = json.loads((base / "ladder_summary.json").read_text())
        todo += [(d, s, wdir) for d in sorted(p for p in base.iterdir() if (p / "prepare.json").exists())]
    for d, std, wdir in todo:
        prep = json.loads((d / "prepare.json").read_text())
        name, n = d.name, prep["batch_shots"]
        m8 = marks(d / "prepare.json")
        wide = wdir / f"{name}.json"
        m131 = marks(wide) if wide.exists() and name != "surface_d9" else None
        dec = {"GF256": None, std[name]["standard"]["decoder"]: ""}
        if (d / "compare/00000.correlated.npy").exists():
            dec["correlated matching"] = ".correlated"
        if (d / "compare/00000.relay50.npy").exists():  # HGP65: Relay-BP besides BP+OSD
            dec["relay50"] = ".relay50"
        if (TESS / name / "00000.npy").exists():
            dec["Tesseract"] = TESS / name
        acc = {k: dict(F=0, both=0, x_only=0, g_only=0, c8=0, c131=0) for k in dec}
        shots = 0
        for b in sorted((d / "batches").glob("*.npz")):
            z = np.load(b)
            y, g = z["y"].astype(np.int64), z["g"].astype(np.int64)
            base = int(b.stem) * n
            gw = g != y
            for k, suf in dec.items():
                if suf is None:
                    h = g
                elif isinstance(suf, Path):
                    h = np.load(suf / f"{b.stem}.npy").astype(np.int64)
                else:
                    h = np.load(d / "compare" / f"{b.stem}{suf}.npy").astype(np.int64)
                w = h != y
                a = acc[k]
                a["F"] += int(w.sum())
                a["both"] += int((w & gw).sum())
                a["x_only"] += int((w & ~gw).sum())
                a["g_only"] += int((~w & gw).sum())
                for i in np.flatnonzero(w & (h == g)):
                    s = base + int(i)
                    a["c8"] += m8.get(s, 0)
                    if m131 is not None:
                        a["c131"] += m131.get(s, 0)
            shots += len(y)
        code, _, dist = prep["setting"].partition(":")
        for k, a in acc.items():
            f0, f1 = floor(a["both"], a["x_only"], a["g_only"]) if k != "GF256" else (0.0, 0.0)
            rows.append(dict(
                setting=name, code={"surface": "surface", "colour": "color", "bb72": "BB72", "hgp65": "HGP65"}[code or name],
                distance=dist or {"bb72": 6}.get(name, ""), p=prep["p"], shot_set="ladder", shots=shots,
                detectors=prep.get("detectors"), observables=prep.get("observables"), faults=prep.get("faults"),
                decoder={"matching": "matching", "bp_osd": "BP+OSD", "relay50": "Relay-BP"}.get(k, k),
                failures=a["F"], ler=a["F"] / shots, both=a["both"], only_this=a["x_only"], only_gf256=a["g_only"],
                floor=f0, floor_lo95=f1,
                marked_8192=a["c8"], ceiling_8192=upper(a["F"] - a["c8"], a["F"]),
                marked_131072=a["c131"] if m131 is not None else "",
                ceiling_131072=upper(a["F"] - a["c131"], a["F"]) if m131 is not None else ""))
    # Surface d = 9 with 300 GF256 failures on a larger, separate shot set (GF256 only).
    prep = json.loads((NEWD9 / "prepare.json").read_text())
    w = json.loads((L131 / "surface_d9.json").read_text())
    F = prep["gf_failures"]
    rows.append(dict(
        setting="surface_d9", code="surface", distance=9, p=prep["p"], shot_set="ladder_d9_large",
        shots=prep["shots"], detectors=prep["detectors"], observables=prep["observables"], faults=prep["faults"],
        decoder="GF256", failures=F, ler=F / prep["shots"], both="", only_this="", only_gf256="",
        floor=0.0, floor_lo95=0.0, marked_8192=prep["marked"], ceiling_8192=upper(F - prep["marked"], F),
        marked_131072=w["marked"], ceiling_131072=upper(F - w["marked"], F)))
    return rows


def campaign():
    plan = json.loads((CAMP / "public-plan.json").read_text())["grid"]
    out = []
    for r in csv.DictReader(open(CAMP / "intervals.csv")):
        g = plan[r["id"]]
        r.update(family=g["family"], qubits=g["qubits"], detectors=g["detectors"],
                 observables=g["observables"], dem_terms=g["dem_terms"])
        out.append(r)
    return out


def width():
    out = []
    for line in open(WIDTH):
        if not line.startswith("{"):
            continue
        r = ast.literal_eval(line)
        if r["arm"] == "GF256" and r["width"] in (8192, 131072):
            out.append(dict(key=r["key"], width=r["width"], failures=r["failures"],
                            marked=r["marked_single_width"], ceiling=r["upper_single_width"],
                            audit_s_median=r["audit_s_median"], audit_s_max=r["audit_s_max"],
                            worker_peak_gib=r["worker_peak_gib"]))
    return out


def timing():
    """Audit cost at width 131,072 (12 workers) and GF256 decoding cost, ladder settings."""
    out = []
    files = [(f, (NEWD9 if f.stem == "surface_d9" else LAD / f.stem)) for f in sorted(L131.glob("*.json"))]
    files += [(f, HGP / "ladder" / f.stem) for f in sorted((HGP / "ladder131").glob("*.json"))]
    # long-beam Tesseract CPU time per shot: d = 3-7 on the laptop, d = 9 on the AWS c7a.48xlarge
    tess = {}
    for tf in (TESS / "timing.json", TESS_D9_TIMING):
        if tf.exists():
            tess.update({k: v["ms_per_shot"] for k, v in json.loads(tf.read_text()).items()})
    for f, pdir in files:
        w = json.loads(f.read_text())
        name = f.stem
        prep = json.loads((pdir / "prepare.json").read_text())
        out.append(dict(setting=name, detectors=prep.get("detectors"), faults=prep.get("faults"),
                        shots=w["shots"], failures=w["audited"], marked=w["marked"],
                        audit_s_median=w["audit_s_median"], audit_s_mean=w["audit_s_mean"],
                        audit_s_max=w["audit_s_max"], audit_wall_s_12workers=w["audit_wall_s"],
                        audit_worker_peak_mib=w["audit_worker_peak_mib"],
                        gf256_ms_per_shot=prep.get("gf_ms_per_shot"),
                        tesseract_long_ms_per_shot=tess.get(name, "")))
    return out


TORIC = [  # toric/README.md of the repository: blind limits, simultaneous 95% over four pairs
    dict(d=4, decoder="UIUF", failures=2210, marked=1986, blind_lo=0.02155, blind_hi=0.11845, true_H=0.09983504, true_note="exact"),
    dict(d=4, decoder="GF", failures=2019, marked=2019, blind_lo=0.0, blind_hi=0.00252, true_H=0.000000169, true_note="exact"),
    dict(d=6, decoder="UIUF", failures=905, marked=539, blind_lo=0.31523, blind_hi=0.44612, true_H=0.40589, true_note="estimated, 95% [0.40073, 0.41096]"),
    dict(d=6, decoder="GF", failures=540, marked=540, blind_lo=0.0, blind_hi=0.00936, true_H=0.00000406, true_note="estimated, 95% [0, 0.000474]"),
]


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


write("ladder.csv", ladder())
write("campaign.csv", campaign())
write("width.csv", width())
write("toric.csv", TORIC)
write("timing.csv", timing())
