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
                Every shot set is cut at its 300th GF256 failure (see STOP).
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
NEWD9 = ROOT / "overnight-20261222/ladder-d9/surface_d9"  # rotated surface d = 9, run to 300 GF256 failures
MATCH9 = ROOT / "matching-d9-20261227"  # plain and correlated matching on the saved NEWD9 shots
TESS = ROOT / "overnight-20261222/tesseract-color-long"  # long-beam Tesseract predictions on the colour ladder
TESS_D9_TIMING = ROOT / "aws-tess/results/out/timing.json"  # d = 9 Tesseract timing (AWS run)
HGP = ROOT / "hgp65-20261223"  # local folder of the HGP65 run: HGP65 at p = 0.1%, run like the ladder (prepare, re-audit, BP+OSD)
CAMP = ROOT / "aws-v05/results/study"
WIDTH = ROOT / "overnight-20261222/width-summary.txt"
A = 0.05
# Shots were drawn in batches until GF256 had at least STOP failures. Each set is cut at its STOP-th
# failure. Clopper-Pearson limits then stay valid for the fraction of any set of shots that are GF256
# failures of a given kind: more such failures can only end the run earlier. Every limit below has
# this form (marked shots, shots both decoders fail and shots only GF256 fails are GF256 failures).
STOP = 300


def lower(k, n, a=A):
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def upper(k, n, a=A):
    return 1.0 if k >= n else float(beta.ppf(1 - a, k + 1, n - k))


def floor(both, x_only, g_only, a=A):
    """1 - R_g/R_x and its one-sided lower limit, as in toric/public_audit.py.

    R_g/R_x = P(g fails | x fails) + P(only g fails)/P(x fails). Each term gets an upper
    limit at a/2; the second is the odds of an only-g failure among shots where either fails.
    """
    fx = both + x_only
    if fx == 0:
        return None, None
    q = upper(g_only, fx + g_only, a / 2)
    return 1 - (both + g_only) / fx, lower(x_only, fx, a / 2) - q / (1 - q)


def marks(path):
    return {a["shot"]: a["mark"] for a in json.loads(Path(path).read_text())["audits"]}


def ladder():
    rows = []
    todo = []
    for base, wdir in ((LAD, L131), (HGP / "ladder", HGP / "ladder131")):
        s = json.loads((base / "ladder_summary.json").read_text())
        for d in sorted(p for p in base.iterdir() if (p / "prepare.json").exists()):
            if d.name == "surface_d9":  # the first d = 9 set ended on its time budget; NEWD9 replaces it
                todo.append((NEWD9, MATCH9, s, wdir))
            else:
                todo.append((d, d / "compare", s, wdir))
    for d, pred, std, wdir in todo:
        prep = json.loads((d / "prepare.json").read_text())
        name, n = d.name, prep["batch_shots"]
        files = {"GF256": None, std[name]["standard"]["decoder"]: (pred, "")}
        if (pred / "00000.correlated.npy").exists():
            files["correlated matching"] = (pred, ".correlated")
        if (pred / "00000.relay50.npy").exists():  # HGP65: Relay-BP besides BP+OSD
            files["relay50"] = (pred, ".relay50")
        if (TESS / name / "00000.npy").exists():
            files["Tesseract"] = (TESS / name, "")
        y, g, h = [], [], {k: [] for k in files}
        for k, b in enumerate(sorted((d / "batches").glob("*.npz"))):
            z = np.load(b)
            assert int(b.stem) == k and len(z["y"]) == n
            y.append(z["y"].astype(np.int64))
            g.append(z["g"].astype(np.int64))
            for dec, src in files.items():
                h[dec].append(g[-1] if src is None else np.load(src[0] / f"{b.stem}{src[1]}.npy").astype(np.int64))
        y, g = np.concatenate(y), np.concatenate(g)
        drawn = len(y)
        gf = np.flatnonzero(g != y)
        assert len(gf) >= STOP, (name, len(gf))
        shots = int(gf[STOP - 1]) + 1
        y, g = y[:shots], g[:shots]
        mark = {}
        for width, path in ((8192, d / "prepare.json"), (131072, wdir / f"{name}.json")):
            mark[width] = np.zeros(shots, bool)
            for s, m in marks(path).items():
                if s < shots:
                    mark[width][s] = bool(m)
        gw = g != y
        code, _, dist = prep["setting"].partition(":")
        for k in files:
            p = np.concatenate(h[k])[:shots]
            w = p != y
            fails, both = int(w.sum()), int((w & gw).sum())
            x_only, g_only = fails - both, int((gw & ~w).sum())
            c8, c131 = (int((mark[v] & w & (p == g)).sum()) for v in (8192, 131072))
            f0, f1 = floor(both, x_only, g_only) if k != "GF256" else (0.0, 0.0)
            rows.append(dict(
                setting=name, code={"surface": "surface", "colour": "color", "bb72": "BB72", "hgp65": "HGP65"}[code or name],
                distance=dist or {"bb72": 6}.get(name, ""), p=prep["p"], shots_drawn=drawn, shots=shots,
                detectors=prep.get("detectors"), observables=prep.get("observables"), faults=prep.get("faults"),
                decoder={"matching": "matching", "bp_osd": "BP+OSD", "relay50": "Relay-BP"}.get(k, k),
                failures=fails, ler=fails / shots, both=both, only_this=x_only, only_gf256=g_only,
                floor=f0, floor_lo95=f1,
                marked_8192=c8, ceiling_8192=upper(fails - c8, fails),
                marked_131072=c131, ceiling_131072=upper(fails - c131, fails)))
    return rows


# Qubits the operation circuits act on. The plan holds Stim's num_qubits, the highest index plus one,
# which is larger here because these circuits number their qubits on a sparse grid.
USED = {"transversal_CNOT_d3": 34, "transversal_CNOT_d5": 98, "transversal_CNOT_d7": 194,
        "merge_split_d3": 41, "merge_split_d5": 109, "merge_split_d7": 209,
        "surgery_CNOT_d3": 65, "surgery_CNOT_d5": 169}


def campaign():
    plan = json.loads((CAMP / "public-plan.json").read_text())["grid"]
    out = []
    for r in csv.DictReader(open(CAMP / "intervals.csv")):
        g = plan[r["id"]]
        r.update(family=g["family"], qubits=USED.get(g["test"], g["qubits"]), detectors=g["detectors"],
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
