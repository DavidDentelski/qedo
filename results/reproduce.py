"""Recalculate every endpoint from aggregate counts. No shot data or decoder required."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from statistics import median

from scipy.stats import beta

BASE = Path(__file__).resolve().parent
ARMS = ("GF-default", "GF256")
TARGET = 0.05
INK, TEAL, BLUE, AMBER, GREY = "#183148", "#007d72", "#3158aa", "#ab541a", "#567084"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (BASE / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def lo(x, n, a):
    return float(beta.ppf(a, x, n - x + 1)) if x else 0.0


def hi(x, n, a):
    return float(beta.isf(a, x + 1, n - x)) if x < n else 1.0


def contrast(f, x, y, a):
    if not f:
        return None, 1.0

    def odds(p):
        return p / (1 - p) if p < 1 else math.inf

    lower = lo(x, f, a / 2) - odds(hi(y, f + y, a / 2))
    upper = hi(x, f, a / 2) - odds(lo(y, f + y, a / 2))
    return lower if math.isfinite(lower) else None, upper


def verify_row(row, tail):
    r = row
    key = r["key"] + "/" + r["decoder"]

    def same(field, expected):
        actual = r[field]
        ok = (
            actual == ""
            if expected is None
            else math.isclose(float(actual), expected, abs_tol=1e-12, rel_tol=2e-10)
        )
        require(ok, f"{key} failed {field}")

    n, f, rf, rm, x, y, ux, uy = (
        int(r[k])
        for k in (
            "shots",
            "failures",
            "ref_failures",
            "ref_marked",
            "gain_a_only",
            "gain_b_only",
            "upper_a_only",
            "upper_b_only",
        )
    )
    require(
        n > 0
        and 0 <= rm <= rf <= n
        and 0 <= x <= f <= n
        and 0 <= y <= rf
        and f - x == rf - y
        and f + y <= n,
        key + " gain counts",
    )
    comparator = ARMS[1] if r["decoder"] == ARMS[0] else ARMS[0]
    method = (
        "pool" if r["campaign"] == "main" else "direct" if r["decoder"] in ARMS else "paired"
    )
    require(
        r["mode"] == "reanalysis" and r["comparator"] == comparator and r["method"] == method,
        key + " method",
    )
    same("LER", f / n)
    same("LER_lo", lo(f, n, tail))
    same("LER_hi", hi(f, n, tail))
    same("endpoint_alpha", tail)
    same("confidence", 1 - 2 * tail)
    same("target", TARGET)
    same("floor_one_sided", lo(rm, n, 2 * tail))
    lower, gain_hi = contrast(f, x, y, tail)
    same("gain", (f - rf) / f if f else None)
    same("gain_lo", lower)
    same("gain_hi", gain_hi)
    if method == "paired":
        require(
            0 <= ux <= f and 0 <= uy <= rm and f - ux == rm - uy and f + uy <= n,
            key + " contrast counts",
        )
        require(
            not r["candidate_marked"] and not r["unmarked"], key + " unexpected direct marks"
        )
        count = rm

        def bound(a):
            return contrast(f, ux, uy, a)[1]
    else:
        count = int(r["candidate_marked"])
        require(
            0 <= count <= f and ux == f - count == int(r["unmarked"]) and uy == 0,
            key + " marks",
        )

        def bound(a):
            return hi(f - count, f, a)

    low = max(0.0, lower or 0.0)
    upper = bound(tail)
    same("low", low)
    same("high", upper)
    same("upper_one_sided", bound(2 * tail))
    same("conventional", 1 - lo(count, n, tail / 2) / hi(f, n, tail / 2))
    verdict = (
        "inspect"
        if low > upper
        else "near_optimal"
        if upper < TARGET
        else "achievable_gain"
        if low > TARGET
        else "unresolved"
    )
    require(r["verdict"] == verdict, key + " verdict")


def validate():
    provenance = json.loads((BASE / "provenance.json").read_bytes())
    for name in ("intervals.csv", "timing.csv"):
        require(
            hashlib.sha256((BASE / name).read_bytes()).hexdigest()
            == provenance["sha256"][name],
            name + " digest",
        )
    rows = read("intervals.csv")
    timing = read("timing.csv")
    cases = {r["key"]: int(r["draws"]) for r in timing}
    require(
        len(rows) == 160 and len(cases) == len(timing) == 29 and sum(cases.values()) == 6438000,
        "Incomplete grid",
    )
    index = {(r["key"], r["decoder"]): r for r in rows}
    require(
        len(index) == len(rows) and all((k, d) in index for k in cases for d in ARMS),
        "Missing or duplicate decoder",
    )
    for r in rows:
        verify_row(r, 0.05 / (2 * len(rows)))
        ref = index[r["key"], r["comparator"]]
        require(
            cases[r["key"]] == int(r["shots"])
            and ref["failures"] == r["ref_failures"]
            and ref["candidate_marked"] == r["ref_marked"],
            r["key"] + " reference counts",
        )
    for r in timing:
        for name, col in zip(ARMS, ("gf_s", "gf256_s"), strict=True):
            require(
                math.isclose(float(index[r["key"], name]["decoder_cpu_s"]), float(r[col])),
                r["key"] + " timing",
            )
    return rows, timing, index


def label(key):
    code, mode, rate = key.split("_")
    names = {"bb": "BB72", "hp": "HGP65", "h34": "HGP34"}
    if code not in names:
        names[code] = {"s": "Surface", "c": "XYZ", "D": "Superdense"}[code[0]] + " d" + code[1:]
    return (
        f"{names[code]}   ·   {int(rate) / 10:.1f}%   "
        + {"u": "unequal", "v": "uniform", "z": "Z-biased"}[mode]
    )


def group_keys(index, section):
    return sorted(k for (k, d), r in index.items() if d == ARMS[0] and r["campaign"] == section)


def summary(rows, timing, index):
    main = group_keys(index, "main")
    other = group_keys(index, "breadth")
    require(len(main) == 18 and len(other) == 11, "Campaign sizes")

    def med(rs, k):
        return median(float(r[k]) for r in rs)

    def passes(rs, k):
        return sum(float(r[k]) < TARGET for r in rs)

    def total(key):
        return sum(int(r[key] or 0) for r in timing)

    def hours(key):
        return sum(float(r[key]) for r in timing) / 3600

    def nonconverged(arm):
        return sum(int(r["nonconverged"]) for r in rows if r["decoder"] == arm)

    def outcomes(verdict):
        return sum(r["verdict"] == verdict for r in rows)

    def rate(key, d, col):
        return f"{float(index[key, d][col]):.2%}"

    lines = [
        "# Guided Frontier reanalysis",
        "",
        "Both public configurations decoded the same 6,438,000 archived draws across 29 settings. The 160 rows include 58 public GF results and 102 reused non-GF results. This reanalysis uses existing trials. Independent confirmation requires fresh seeds.",
        "",
        "## How much does pairing help?",
        "",
        "Each of the 18 main settings uses the same candidate failures and marks in both calculations. The separate method bounds the decoder failure rate from above and the mark rate from below, splitting the upper endpoint budget equally. The paired method bounds the unmarked share of failures directly.",
        "",
        "| Public decoder | Separate median upper | Paired median upper | Separate below 5% | Paired below 5% |",
        "|---|---:|---:|---:|---:|",
    ]
    for d in ARMS:
        rs = [index[k, d] for k in main]
        lines.append(
            f"| {d} | {med(rs, 'conventional'):.2%} | **{med(rs, 'high'):.2%}** | {passes(rs, 'conventional')}/18 | {passes(rs, 'high')}/18 |"
        )
    lines += [
        "",
        "GF-default met the target on all nine XYZ color settings and the three Z-biased surface settings. On the uniform surface circuit at 0.3%, switching to GF256 gives a lower confidence bound of 6.31% relative improvement. The five remaining surface comparisons are unresolved. Distances in the figure are nominal. The XYZ d5 circuit has circuit distance 3.",
        "",
        "![Upper limits for each main setting](main-bounds.png)",
        "",
        "## Accuracy, remaining improvement and cost",
        "",
        "Medians across settings give each setting equal weight. Decoder time is CPU time per shot, excluding setup and audit. Public GF was timed in the replay. Other timings come from the original machines and support only rough cost comparisons. Matching applies to the nine surface settings.",
        "",
        "| Main decoder | Settings | Median block LER | Median upper limit | Median µs per shot |",
        "|---|---:|---:|---:|---:|",
    ]
    for d in (*ARMS, "BP_OSD", "BP0", "Tesseract", "MWPM", "Correlated"):
        rs = [r for r in rows if r["campaign"] == "main" and r["decoder"] == d]
        times = [
            1e6 * float(r["decoder_cpu_s"]) / int(r["shots"]) for r in rs if r["decoder_cpu_s"]
        ]
        name = {"BP_OSD": "BP+OSD-4", "BP0": "BP+OSD-0", "Correlated": "Correlated MWPM"}.get(
            d, d
        )
        lines.append(
            f"| {name} | {len(rs)} | {med(rs, 'LER'):.3%} | {med(rs, 'high'):.2%} | {median(times):,.1f} |"
        )
    lines += [
        "",
        "## Secondary settings",
        "",
        "The table reports direct audits for both public configurations. Each upper limit concerns relative reduction in logical block error. A limit above 5% leaves the target unresolved unless the gain lower bound already exceeds it.",
        "",
        "| Setting | Shots | Default LER | Default upper | GF256 LER | GF256 upper |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in other:
        lines.append(
            "| "
            + label(k)
            + f" | {int(index[k, ARMS[0]]['shots']):,} | "
            + " | ".join(rate(k, d, col) for d in ARMS for col in ("LER", "high"))
            + " |"
        )
    lines += [
        "",
        "GF256 met the 5% target on HGP34 and Superdense d5. Neither public configuration resolved either BB72 setting. In the Z-biased BB72 data, 50 of 331 GF-default failures and 48 of 336 GF256 failures remained unmarked.",
        "",
        "![Intervals for both GF arms](secondary-bounds.png)",
        "",
        "## Checks and interpretation",
        "",
        f"- Of 160 comparisons, {outcomes('near_optimal')} gave an upper bound below 5%, {outcomes('achievable_gain')} gave a lower bound above 5% and {outcomes('unresolved')} were unresolved.",
        f"- Nonconverged shots out of 6,438,000 per configuration totaled {nonconverged('GF-default'):,} for GF-default and {nonconverged('GF256'):,} for GF256. The fallback is a zero frame.",
        f"- {total('compared'):,} predicted frames had an archived counterpart. The comparison found {total('frame_mismatches'):,} frame differences and {total('nc_batches_changed'):,} batches with different nonconvergence counts. Unavailable comparisons are blank.",
        f"- Recorded prediction time was {hours('gf_s'):.3f} CPU-hours for GF-default and {hours('gf256_s'):.3f} for GF256. The evaluator used {hours('evaluator_s'):.3f} CPU-hours, including {hours('audit_s'):.3f} for new audits. These figures exclude initialization and idle time.",
        f"- The binary pool reused {total('reused_traces'):,} aligned donor traces and {total('reused_marks'):,} marks. The replay computed {total('new_audits'):,} new audits, including secondary failures.",
        "- The 5% threshold is strict. The 95% family allocation gives each of the two headroom endpoints per row a tail of 0.05/320. The separate comparison and auxiliary LER intervals are diagnostic. A low upper limit concerns the fixed model and decoder information.",
        "- GF-default is the comparison for achievable gain. Its own comparator is GF256. Signed gains, negative results and unresolved rows remain in the CSV. A missing gain lower limit is unbounded.",
        "- On the main grid, GF256 and BP+OSD-0 are held out. Other secondary decoders use paired contrasts against GF-default marks. Timing blanks indicate missing measurements.",
        "",
        "## Reproduce from aggregate counts",
        "",
        "Run the following from the top-level folder with the installed Python environment.",
        "",
        "```bash",
        "python results/reproduce.py --check",
        "python results/reproduce.py --out rebuilt",
        "```",
        "",
        "The first command verifies the file digests, coverage, counts and binomial calculations. The second regenerates this summary and both figures. Use a fresh output directory. The original shot-level replay requires the private checkpoints described in the [reanalysis guide](../docs/REANALYSIS.md).",
        "",
        "[All rows](intervals.csv) · [Timing and comparisons](timing.csv) · [Provenance](provenance.json)",
        "",
    ]
    return "\n".join(lines)


def figures(dest, index, section):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    primary = section == "main"
    keys = group_keys(index, section)
    palette = (TEAL, BLUE)
    size = (11.4, 8.8 if primary else 7.6)
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    fig.subplots_adjust(left=0.29, right=0.974, top=0.795, bottom=0.12, wspace=0.1)
    title = (
        "Paired and separate upper bounds"
        if primary
        else "Remaining improvement across code families"
    )
    subtitle = (
        "Same trials and error budget   /   18 main settings"
        if primary
        else "Direct, frame-specific audits   /   11 secondary settings"
    )
    fig.text(0.038, 0.945, title, fontsize=20, color=INK, weight="bold")
    fig.text(0.04, 0.905, subtitle, fontsize=11, color=GREY)
    if primary:
        legend = [
            Line2D(
                [], [], marker="o", markersize=7, color=GREY, linestyle="None", label="Paired"
            ),
            Line2D(
                [],
                [],
                marker="o",
                markersize=7,
                mec=GREY,
                mfc="white",
                linestyle="None",
                label="Separate",
            ),
        ]
    else:
        legend = [Line2D([], [], color=GREY, marker="o", label="Lower to upper limit")]
    legend.append(Line2D([], [], color=AMBER, ls="--", label="5% target"))
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.934),
        ncol=len(legend),
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        handlelength=1.5,
        columnspacing=1.2,
    )
    xmax = max(
        float(index[k, d][col])
        for k in keys
        for d in ARMS
        for col in (("high", "conventional") if primary else ("high",))
    )
    limit = max(0.06, xmax * 1.08)
    for ax, d, color in zip(axes, ARMS, palette, strict=True):
        name = {"GF256": "GF-all"}.get(d, d)
        ax.set_title(name, loc="left", color=color, weight="bold", fontsize=13, pad=10)
        ax.set_axisbelow(True)
        ax.set_xlim(0, limit)
        ax.set_ylim(len(keys) - 0.45, -0.55)
        ax.set_yticks(range(len(keys)), [label(k) for k in keys], fontsize=9.8)
        ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0 if limit > 0.12 else 1))
        ax.tick_params(length=0, pad=8, colors=INK)
        ax.grid(axis="x", color="#dce4ea", lw=0.7)
        ax.spines[:].set_visible(False)
        for i, k in enumerate(keys):
            r = index[k, d]
            a, b = (
                float(r[field])
                for field in (("high", "conventional") if primary else ("low", "high"))
            )
            if i % 2 == 0:
                ax.axhspan(i - 0.48, i + 0.48, color="#f2f6f8", zorder=0)
            ax.hlines(i, a, b, color=color if not primary else "#99aab7", lw=2)
            ax.plot(a, i, "o" if primary else "|", ms=6 if primary else 10, color=color)
            ax.plot(
                b,
                i,
                "o",
                ms=6,
                color=color if not primary else GREY,
                mfc=color if not primary else "white",
                mew=1.3,
            )
        ax.axvline(0.05, color=AMBER, ls="--", lw=1.3, zorder=1)
    fig.text(
        0.29,
        0.035,
        "Upper limit on relative LER reduction" if primary else "Relative LER reduction",
        color=INK,
        fontsize=11,
    )
    fig.text(0.975, 0.035, "QEDO    /    Reanalysis", color=GREY, fontsize=9, ha="right")
    fig.savefig(
        dest / ("main-bounds.png" if primary else "secondary-bounds.png"),
        dpi=180,
        facecolor="white",
    )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check", action="store_true", help="Verify the published aggregates and summary"
    )
    mode.add_argument("--out", type=Path, help="Write the summary and plots to a new directory")
    args = p.parse_args()
    rows, timing, index = validate()
    content = summary(rows, timing, index)
    if args.check:
        require((BASE / "README.md").read_text(encoding="utf8") == content, "Summary differs")
        print("Verified 160 rows, 29 settings, 6,438,000 archived draws and the summary.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        for name in ("intervals.csv", "timing.csv", "provenance.json", "reproduce.py"):
            shutil.copyfile(BASE / name, args.out / name)
        (args.out / "README.md").write_text(content, encoding="utf8")
        for section in ("main", "breadth"):
            figures(args.out, index, section)
        print("Created tables and figures in", args.out)


if __name__ == "__main__":
    main()
