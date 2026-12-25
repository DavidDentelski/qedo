# Paper data

Data, circuits and scripts behind every figure and table of the paper "QEDO: software for certified audits of decoder optimality". The results were produced with QEDO 0.5.0b1 (git tag `v0.5.0b1`).

## Contents

| Path | What it holds | Used for |
|---|---|---|
| `circuits/*.stim` | The ten distance-ladder circuits: rotated surface and color codes at distances 3 to 9 and BB72 at uniform p = 0.3%, HGP65 at p = 0.1% | Fig. 1, Tables I and III |
| `data/ladder.csv` | Per setting and decoder: shots, failures, paired counts against GF256, floors with their one-sided 95% limits, marks and 95% ceilings at search widths 8,192 and 131,072 | Fig. 1 |
| `data/rstar.csv` | Certified 95% intervals on the optimal logical error rate | Table I |
| `data/campaign.csv` | The 172 rows of the 60-setting campaign, with code sizes | Fig. 2, Table II |
| `data/timing.csv` | Audit time and memory at width 131,072, GF256 and long-beam Tesseract decoding time | Fig. 3 |
| `data/width.csv` | GF256 failures, marks and ceilings at widths 8,192 and 131,072 on nine archived settings | Table III |
| `data/toric.csv` | The blind toric-code check against the exact optimum | Validation |
| `figures/fig_*.pdf` | The three figures | Figs. 1 to 3 |

The campaign's plan, circuits and full outputs are in [`study/`](../study) and [`results/`](../results), and the toric check in [`toric/`](../toric).

## Reproduce

Figures and Table I from the CSV files, with Python 3.12, NumPy, SciPy and Matplotlib:

```bash
python paper/data/rstar.py
python paper/figures/make_figures.py
```

`rstar.py` rewrites `data/rstar.csv`. `make_figures.py` writes the PDF figures and PNG previews next to itself.

`data/collect.py` documents how the CSV files were derived from the raw run outputs (decoder predictions, true sectors and audit marks). Those outputs are large and are not included. It reads no seed or private fault file.

## Statistics

Ceilings and floors in `ladder.csv` are one-sided 95% limits for each setting and decoder. The floor is a lower limit on 1 − R_GF256/R, conditional on the shots where only one of the two decoders fails. Table III uses confidence 1 − 0.05/160, the level of the archived study's 160 simultaneous comparisons. On the ladder, shots were drawn in batches until GF256 had at least 300 failures; this does not affect the GF256 ceilings, while the error-rate intervals and the other decoders' bounds treat the number of shots as fixed.

## Circuits

Surface and color circuits are Stim's generated `surface_code:rotated_memory_x` and `color_code:memory_xyz` circuits with d rounds. `bb72.stim` adapts the X circuit of QArena's `bb72-bravyi-v1` (Apache License 2.0, see [`third_party/qarena`](../third_party/qarena)) with uniform noise at p = 0.3%, starting from `study/circuits/bb_v_4_X.stim`. `hgp65.stim` sets uniform noise on `study/circuits/hp_v_3_X.stim`.
