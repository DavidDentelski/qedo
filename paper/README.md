# Paper data

Data, circuits and scripts behind every figure and table of the paper "QEDO: software for certified audits of decoder optimality" ([arXiv:2612.45429](https://arxiv.org/abs/2612.45429)). The results were produced with QEDO 0.5.0b1 (git tag `v0.5.0b1`), the qubit-loss audit with QEDO 0.7.0.

## Contents

| Path | What it holds | Used for |
|---|---|---|
| `circuits/*.stim` | The ten distance-ladder circuits: rotated surface and color codes at distances 3 to 9 and BB72 at uniform p = 0.3%, HGP65 at p = 0.1% | Fig. 1, Tables I and III |
| `data/ladder.csv` | Per setting and decoder: shots, failures, paired counts against GF256, floors with their one-sided 95% limits, marks and 95% ceilings at search widths 8,192 and 131,072 | Fig. 1 |
| `data/rstar.csv` | 95% intervals on the optimal logical error rate | Table I |
| `data/campaign.csv` | The 172 rows of the extended benchmark (the 60-setting campaign), with code sizes | Table II |
| `data/timing.csv` | Audit time and memory at width 131,072, GF256 and long-beam Tesseract decoding time | Fig. 2 |
| `data/width.csv` | GF256 failures, marks and ceilings at widths 8,192 and 131,072 on nine archived settings | Table III |
| `data/toric.csv` | The blind toric-code check against the exact optimum | Validation |
| `data/loss.csv`, `circuits/loss/*.stim.xz`, `loss/*.py` | The audit of BMPE under qubit loss: counts, circuits and scripts | Table IV |
| `figures/fig_ladder.pdf`, `figures/fig_cost.pdf` | The paper's two figures | Figs. 1 and 2 |
| `figures/fig_campaign.pdf` | GF256's ceiling in every setting of the extended benchmark | Not in the paper |

The campaign's plan, circuits and full outputs are in [`study/`](../study) and [`results/`](../results), and the toric check in [`toric/`](../toric).

## Reproduce

Figures and Table I from the CSV files, with Python 3.12, NumPy, SciPy and Matplotlib:

```bash
python paper/data/rstar.py
python paper/figures/make_figures.py
```

`rstar.py` rewrites `data/rstar.csv` and prints the joint interval for correlated matching at d = 7. `make_figures.py` writes the PDF figures and PNG previews next to itself.

`data/collect.py` documents how the CSV files were derived from the raw run outputs (decoder predictions, true sectors and audit marks). Those outputs are large and are not included. It reads no seed or private fault file.

## Statistics

On the ladder only GF256's failures are audited. For every other decoder, a failure counts as marked only if GF256 made the same wrong choice on that shot and its failure was marked; all others count as unmarked. The ceilings of the other decoders are therefore valid but looser than an audit of their own failures would give.

Ceilings and floors in `ladder.csv` are one-sided 95% limits for each setting and decoder. Table III uses confidence 1 − 0.05/160, the level of the archived study's 160 simultaneous comparisons.

On the ladder, shots were drawn in batches until GF256 had at least 300 failures. Each shot set is cut at its 300th GF256 failure (`shots`; `shots_drawn` is the number drawn). Clopper-Pearson limits then stay valid for any fraction that counts GF256 failures of a given kind among a given set of shots, because more such failures can only end the run earlier. All limits here have this form: marked shots, shots where both decoders fail, and shots where only GF256 fails are all GF256 failures.

The floor is a lower limit on 1 − R_GF256/R, where R_GF256/R = P(GF256 fails | R fails) + P(only GF256 fails)/P(R fails). Each term gets an upper limit at 97.5%, as in `toric/public_audit.py`. An earlier version of `ladder.csv` treated the number of shared failures as fixed, which made its floors too high.

## Qubit loss

Table IV audits belief matching with Pauli envelopes (BMPE, [arXiv:2612.40386](https://arxiv.org/abs/2612.40386)) from its public code, [atomloss](https://github.com/liupengy19/atomloss) at commit `1caf4db`, on that paper's surface-code memories: Mid-SWAP extraction, 3d rounds, half loss at p = 0.8% and pure loss at p = 2%. `loss.csv` holds the audited shots, failures and marks at search width 8,192, and the published failures of BMPE and Envelope-MLE on 100,000 shots.

Each measured atom is one chain of mutually exclusive outcomes, and its loss flag is a detector. The circuits follow the envelope model that both decoders use. The atomloss simulator also removes the Pauli noise of gates that a lost atom skips. `sampled_failures` / `sampled_shots` is BMPE's failure rate on our circuits; it agrees with the published rate within statistical error at every setting.

Two environments are needed: atomloss for the circuit and BMPE, QEDO for sampling and the audit. For half loss at d = 5:

```bash
python paper/loss/make_circuit.py ATOMLOSS half 5 half_d5.stim   # atomloss; or unpack circuits/loss/half_d5.stim.xz
python paper/loss/sample.py half_d5.stim 20000 SEED run          # QEDO
python paper/loss/decode.py ATOMLOSS half 5 run                  # atomloss
python paper/loss/audit.py half_d5.stim run 4                    # QEDO
```

`ATOMLOSS` is a clone of that repository. New shots and marks give slightly different counts. One failure takes about 5 CPU seconds at d = 5 and 25 CPU minutes at d = 9, where a worker needs up to 12 GB of memory.

## Circuits

Surface and color circuits are Stim's generated `surface_code:rotated_memory_x` and `color_code:memory_xyz` circuits with d rounds. `bb72.stim` adapts the X circuit of QArena's `bb72-bravyi-v1` (Apache License 2.0, see [`third_party/qarena`](../third_party/qarena)) with uniform noise at p = 0.3%, starting from `study/circuits/bb_v_4_X.stim`. `hgp65.stim` sets uniform noise on `study/circuits/hp_v_3_X.stim`.
