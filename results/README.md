# Guided Frontier reanalysis

Both public configurations decoded the same 6,438,000 archived draws across 29 settings. The 160 rows include 58 public GF results and 102 reused non-GF results. This reanalysis uses existing trials. Independent confirmation requires fresh seeds.

## How much does pairing help?

Each of the 18 main settings uses the same candidate failures and marks in both calculations. The separate method bounds the decoder failure rate from above and the mark rate from below, splitting the upper endpoint budget equally. The paired method bounds the unmarked share of failures directly.

| Public decoder | Separate median upper | Paired median upper | Separate below 5% | Paired below 5% |
|---|---:|---:|---:|---:|
| GF-default | 14.09% | **1.56%** | 0/18 | 12/18 |
| GF256 | 14.18% | **1.68%** | 0/18 | 18/18 |

GF-default met the target on all nine XYZ color settings and the three Z-biased surface settings. On the uniform surface circuit at 0.3%, switching to GF256 gives a lower confidence bound of 6.31% relative improvement. The five remaining surface comparisons are unresolved. Distances in the figure are nominal. The XYZ d5 circuit has circuit distance 3.

![Upper limits for each main setting](main-bounds.png)

## Accuracy, remaining improvement and cost

Medians across settings give each setting equal weight. Decoder time is CPU time per shot, excluding setup and audit. Public GF was timed in the replay. Other timings come from the original machines and support only rough cost comparisons. Matching applies to the nine surface settings.

| Main decoder | Settings | Median block LER | Median upper limit | Median µs per shot |
|---|---:|---:|---:|---:|
| GF-default | 18 | 1.782% | 1.56% | 984.7 |
| GF256 | 18 | 1.661% | 1.68% | 3,289.6 |
| BP+OSD-4 | 18 | 2.434% | 34.89% | 2,791.2 |
| BP+OSD-0 | 18 | 3.989% | 64.31% | 968.3 |
| Tesseract | 18 | 1.754% | 6.35% | 12,452.6 |
| MWPM | 9 | 1.540% | 41.28% | 4.5 |
| Correlated MWPM | 9 | 1.160% | 26.48% | 11.4 |

## Secondary settings

The table reports direct audits for both public configurations. Each upper limit concerns relative reduction in logical block error. A limit above 5% leaves the target unresolved unless the gain lower bound already exceeds it.

| Setting | Shots | Default LER | Default upper | GF256 LER | GF256 upper |
|---|---:|---:|---:|---:|---:|
| Superdense d5   ·   0.2%   uniform | 10,000 | 3.31% | 41.82% | 2.28% | 4.83% |
| Superdense d7   ·   0.2%   uniform | 10,000 | 1.46% | 62.95% | 0.79% | 20.04% |
| Superdense d9   ·   0.2%   uniform | 10,000 | 0.60% | 86.90% | 0.24% | 59.06% |
| BB72   ·   0.4%   uniform | 50,000 | 0.79% | 63.51% | 0.63% | 52.51% |
| BB72   ·   0.5%   Z-biased | 5,000 | 6.62% | 23.27% | 6.72% | 22.25% |
| XYZ d7   ·   0.3%   uniform | 100,000 | 0.35% | 7.61% | 0.36% | 8.20% |
| XYZ d9   ·   0.5%   uniform | 10,000 | 2.01% | 34.88% | 2.18% | 41.88% |
| HGP34   ·   0.3%   uniform | 2,000 | 20.60% | 9.84% | 19.30% | 3.92% |
| HGP65   ·   0.3%   uniform | 1,000 | 42.10% | 23.44% | 40.20% | 18.45% |
| Surface d7   ·   0.5%   uniform | 100,000 | 0.46% | 21.80% | 0.40% | 5.41% |
| Surface d9   ·   0.7%   uniform | 10,000 | 1.38% | 43.53% | 1.31% | 35.49% |

GF256 met the 5% target on HGP34 and Superdense d5. Neither public configuration resolved either BB72 setting. In the Z-biased BB72 data, 50 of 331 GF-default failures and 48 of 336 GF256 failures remained unmarked.

![Intervals for both GF arms](secondary-bounds.png)

## Checks and interpretation

- Of 160 comparisons, 34 gave an upper bound below 5%, 74 gave a lower bound above 5% and 52 were unresolved.
- Nonconverged shots out of 6,438,000 per configuration totaled 0 for GF-default and 0 for GF256. The fallback is a zero frame.
- 6,185,000 predicted frames had an archived counterpart. The comparison found 0 frame differences and 0 batches with different nonconvergence counts. Unavailable comparisons are blank.
- Recorded prediction time was 4.975 CPU-hours for GF-default and 7.140 for GF256. The evaluator used 3.998 CPU-hours, including 3.976 for new audits. These figures exclude initialization and idle time.
- The binary pool reused 100,929 aligned donor traces and 61,010 marks. The replay computed 6,918 new audits, including secondary failures.
- The 5% threshold is strict. The 95% family allocation gives each of the two headroom endpoints per row a tail of 0.05/320. The separate comparison and auxiliary LER intervals are diagnostic. A low upper limit concerns the fixed model and decoder information.
- GF-default is the comparison for achievable gain. Its own comparator is GF256. Signed gains, negative results and unresolved rows remain in the CSV. A missing gain lower limit is unbounded.
- On the main grid, GF256 and BP+OSD-0 are held out. Other secondary decoders use paired contrasts against GF-default marks. Timing blanks indicate missing measurements.

## Reproduce from aggregate counts

Run the following from the top-level folder with the installed Python environment.

```bash
python results/reproduce.py --check
python results/reproduce.py --out rebuilt
```

The first command verifies the file digests, coverage, counts and binomial calculations. The second regenerates this summary and both figures. Use a fresh output directory. The original shot-level replay requires the private checkpoints described in the [reanalysis guide](../docs/REANALYSIS.md).

[All rows](intervals.csv) · [Timing and comparisons](timing.csv) · [Provenance](provenance.json)
