"""Figures for the paper, drawn only from ../data/*.csv.

    python make_figures.py
Fig. 1 (fig_ladder.pdf): headroom brackets on the distance ladder (p = 0.3%) and HGP65 (p = 0.1%).
Fig. 2 (fig_campaign.pdf): GF256's ceiling in every campaign setting, i.e. where the audit works.
Fig. 3 (fig_cost.pdf): audit time per failure, and total audit time relative to decoding.
Colors encode decoder families: GF blue, matching orange, BP-based aqua (validated all-pairs for
color-blind readers), Tesseract yellow (validated against blue, the only color it shares a panel
with). Decoders in the same family differ by fill.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, YELLOW_EDGE = "#f2a600", "#d28e05"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.dpi": 600, "pdf.fonttype": 42,
})
PCT = FuncFormatter(lambda v, _: f"{100 * v:g}%")


def rows(name):
    return list(csv.DictReader(open(DATA / name, encoding="utf8")))


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1
lad = rows("ladder.csv")


def ceiling(r):
    return float(r["ceiling_131072"] or r["ceiling_8192"])


def pick(setting, decoder, shot_set="ladder"):
    for r in lad:
        if r["setting"] == setting and r["decoder"] == decoder and r["shot_set"] == shot_set:
            return r
    raise KeyError((setting, decoder, shot_set))


STYLE = {  # decoder: (face, edge, hatch, label)
    "GF256": (BLUE, BLUE, None, "GF256"),
    "correlated matching": (ORANGE, ORANGE, None, "Correlated matching"),
    "matching": ("white", ORANGE, "/////", "Matching"),
    "BP+OSD": ("white", AQUA, "/////", "BP+OSD"),
    "Relay-BP": (AQUA, AQUA, None, "Relay-BP"),
    "Tesseract": (YELLOW, YELLOW_EDGE, None, "Tesseract"),
}
W = 0.42


def bracket(ax, x, lo, hi, dec, w=W):
    face, edge, hatch, _ = STYLE[dec]
    hi = max(hi, lo + 0.006)  # keep tiny GF256 ceilings visible
    ax.bar(x, hi - lo, bottom=lo, width=w, color=face, edgecolor=edge, linewidth=0.8,
           hatch=hatch, zorder=3)


def present(setting, dec, shot_set="ladder"):
    try:
        pick(setting, dec, shot_set)
        return True
    except KeyError:
        return False


fig = plt.figure(figsize=(7.0, 2.35))
gs = fig.add_gridspec(1, 4, width_ratios=[4.4, 3.4, 1.25, 1.6], wspace=0.12)
axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
panels = [
    ("Rotated surface code", "surface", ["GF256", "correlated matching", "matching"]),
    ("Color code", "colour", ["GF256", "Tesseract"]),
]
shown = set()
for ax, (title, code, decs) in zip(axes, panels):
    for d in (3, 5, 7, 9):
        setting = f"{code}_d{d}"
        here = [dec for dec in decs if present(setting, dec)]
        k = len(here)
        for j, dec in enumerate(here):
            x = d + (j - (k - 1) / 2) * (W + 0.06)
            if dec == "GF256" and setting == "surface_d9":
                r = pick(setting, dec, "ladder_d9_large")
            else:
                r = pick(setting, dec)
            bracket(ax, x, float(r["floor_lo95"]), ceiling(r), dec)
            shown.add(dec)
    ax.set_xticks([3, 5, 7, 9])
    ax.set_xlabel("Distance $d$")
    ax.set_title(title, loc="left", color=INK, pad=3)
# Single-setting panels: BB72 at p = 0.3%, HGP65 at p = 0.1%.
for ax, setting, decs, tick, title in [
        (axes[2], "bb72", ["GF256", "Relay-BP"], "$[[72,12,6]]$", "BB72"),
        (axes[3], "hgp65", ["GF256", "BP+OSD", "Relay-BP"], "$p = 0.1\\%$", "HGP65")]:
    k = len(decs)
    for j, dec in enumerate(decs):
        r = pick(setting, dec)
        bracket(ax, (j - (k - 1) / 2) * (W + 0.06), float(r["floor_lo95"]), ceiling(r), dec)
        shown.add(dec)
    ax.set_xticks([0])
    ax.set_xticklabels([tick])
    ax.set_xlim(-0.3 - 0.24 * k, 0.3 + 0.24 * k)
    ax.set_title(title, loc="left", color=INK, pad=3)
for i, ax in enumerate(axes):
    tidy(ax)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.yaxis.set_major_formatter(PCT)
    ax.axhline(0.05, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=2)
    if i:
        ax.tick_params(labelleft=False)
axes[0].set_ylabel("Headroom $H$")
axes[0].text(2.05, 0.065, "5%", color=INK2, fontsize=6.5, va="bottom")
axes[0].set_xlim(2.0, 10.0)
axes[1].set_xlim(2.2, 9.8)
order = ["GF256", "correlated matching", "matching", "Tesseract", "BP+OSD", "Relay-BP"]
handles = [Patch(facecolor=STYLE[k][0], edgecolor=STYLE[k][1], hatch=STYLE[k][2], linewidth=0.8,
                 label=STYLE[k][3]) for k in order if k in shown]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=len(handles),
           frameon=False, handlelength=1.4, columnspacing=1.6)
save(fig, "fig_ladder")

# ------------------------------------------------------------------ Figure 2
# Where the audit works: GF256's simultaneous 95% ceiling in every campaign setting.
FEW = 30  # below this many failures the ceiling is limited by sampling, not by the audit
gf = [r for r in rows("campaign.csv") if r["decoder"] == "GF256"]
NAMES = {"transversal_CNOT": "Transv. CNOT", "merge_split": "Merge/split", "surgery_CNOT": "Surgery CNOT"}
groups = {}
for r in gf:
    t = r["test"]
    for k, v in NAMES.items():
        t = t.replace(k, v)
    t = t.replace("_d", " $d{=}$")
    if r["family"] == "qLDPC" and r["noise"] != "uniform":
        t += " biased"
    groups.setdefault((r["family"], t), []).append(r)
logic = sorted([k for k in groups if k[0] == "logical_operations"],
               key=lambda k: (k[1][-2], k[1]))
qldpc = [("qLDPC", n) for n in ("HGP34", "HGP65", "BB72", "BB72 biased", "BB90")]
cols = logic + [None] + qldpc
fig, ax = plt.subplots(figsize=(3.4, 2.25))
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_yscale("log")
ax.set_ylim(0.002, 1.25)
ax.yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3, 1.0]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(PCT)
ax.axhspan(0.002, 0.05, color="#eef4fc", zorder=0, lw=0)
ax.axhline(0.05, color=INK2, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
ax.grid(axis="y", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
for i, key in enumerate(cols):
    if key is None:
        continue
    rs = groups[key]
    ps = sorted({float(r["p"]) for r in rs})
    for r in rs:
        h, f = float(r["high"]), int(r["failures"])
        x = i + (ps.index(float(r["p"])) - (len(ps) - 1) / 2) * 0.2
        if f < FEW:
            ax.scatter(x, min(h, 1.0), s=12, marker="o", facecolor="white", edgecolor=INK2,
                       linewidth=0.7, zorder=3, clip_on=False)
        else:
            ax.scatter(x, h, s=12, marker="o", facecolor=BLUE, edgecolor="white", linewidth=0.4,
                       zorder=3, clip_on=False)
ax.set_xticks([i for i, k in enumerate(cols) if k])
ax.set_xticklabels([k[1] for k in cols if k], rotation=90)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.7, len(cols) - 0.3)
sep = len(logic)
ax.axvline(sep, color=GRID, linewidth=0.8)
ax.text((sep - 1) / 2, 1.45, "Surface-code operations", ha="center", va="bottom", fontsize=7, color=INK)
ax.text(sep + 1 + (len(qldpc) - 1) / 2, 1.45, "qLDPC memories", ha="center", va="bottom",
        fontsize=7, color=INK)
ax.text(sep + 3, 0.0026, "near optimal", color=BLUE, fontsize=6.5, va="bottom", ha="center")
ax.set_ylabel("GF256 ceiling on $H$")
handles = [Line2D([], [], ls="", marker="o", ms=3.8, mfc=BLUE, mec="white", label=f"$\\geq${FEW} failures"),
           Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=INK2, label=f"$<${FEW} failures")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.62), ncol=2, frameon=False,
          handletextpad=0.2, borderaxespad=0.1, columnspacing=1.2)
save(fig, "fig_campaign")

# ------------------------------------------------------------------ Figure 3
# Cost: (a) median audit time per failure versus model size; (b) total audit time over total
# GF256 decoding time on the same shots.
tim = rows("timing.csv")
FAM = [("surface", "Rotated surface", "o"), ("colour", "Color", "s"), ("bb72", "BB72", "D"),
       ("hgp65", "HGP65", "^")]
fam = lambda r: r["setting"].split("_")[0]
dist = lambda r: r["setting"].split("_d")[1] if "_d" in r["setting"] else ""
fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.9),
                           gridspec_kw=dict(height_ratios=[1.0, 1.1], hspace=0.6))
for ax in (a, b):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
a.set_xscale("log")
a.set_yscale("log")
a.grid(color=GRID, linewidth=0.5)
a.set_axisbelow(True)
for f, label, mk in FAM:
    rs = sorted([r for r in tim if fam(r) == f], key=lambda r: int(r["faults"]))
    x = [int(r["faults"]) for r in rs]
    y = [float(r["audit_s_median"]) for r in rs]
    a.plot(x, y, color=BLUE, lw=0.7, zorder=2)
    a.scatter(x, y, marker=mk, s=18, facecolor=BLUE, edgecolor="white", linewidth=0.5, zorder=3,
              label=label)
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{1e3 * v:g} ms" if v < 1 else f"{v:g} s"))
a.set_xlabel("Fault mechanisms in the detector error model")
a.set_ylabel("Audit time per failure")
a.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
items = []
for f, label, mk in FAM:
    for r in sorted([r for r in tim if fam(r) == f], key=lambda r: int(r["faults"])):
        ratio = (float(r["audit_s_mean"]) * int(r["failures"])
                 / (int(r["shots"]) * float(r["gf256_ms_per_shot"]) * 1e-3))
        items.append((f"{label} $d{{=}}{dist(r)}$" if dist(r) else label, ratio))
y = list(range(len(items)))[::-1]
b.barh(y, [v for _, v in items], height=0.62, color=BLUE, edgecolor="none")
b.set_yticks(y)
b.set_yticklabels([n for n, _ in items])
b.tick_params(axis="y", length=0)
for yi, (_, v) in zip(y, items):
    b.text(v + 0.006, yi, f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%", va="center",
           fontsize=6.5, color=INK)
b.set_xlim(0, 0.45)
b.xaxis.set_major_formatter(PCT)
b.grid(axis="x", color=GRID, linewidth=0.5)
b.set_axisbelow(True)
b.set_xlabel("Total audit time / total GF256 decoding time")
for ax, lab in ((a, "(a)"), (b, "(b)")):
    fig.text(-0.05, ax.get_position().y1 + 0.015, lab, fontsize=8, color=INK, va="bottom")
save(fig, "fig_cost")
print("done")
