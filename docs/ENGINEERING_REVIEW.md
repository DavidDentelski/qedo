# Engineering review for QEDO 0.3.0b1 (released as QEC Audit)

QEDO is a research beta for simulated circuits. It asks how much a better decoder could reduce block error given the same detector readings and other allowed information. A direct audit needs a simulated fault history for each trial. Hardware syndromes alone are insufficient.

## What each component sees

| Component | Inputs | Responsibility |
|---|---|---|
| Public Guided Frontier predictor | Circuit, basis when applicable and complete syndrome rows | Predict one logical frame per shot in input order. Report convergence and return the zero frame on nonconvergence. |
| Audit evaluator | Simulated fault paths, true frames, predictions and independent random numbers | Check the circuit model and decide which failures count towards the statistical bound. |
| Scorer | Aligned frames, audit evidence and a confidence allocation | Compute block error rates and bounds on potential improvement. |

The two built-in predictors, [GF-default and GF-all](GLOSSARY.md#decoding-and-auditing), run in a separate process using Anthony Leverrier's **unmodified Guided Frontier v1.0.0**. The worker checks the installed source against the [pinned release](../src/qedo/gf-v1.json). It processes each syndrome as a single row.

The evaluator includes code adapted from **Guided Frontier 1.1.2+bb12** for model compilation, path tracking and probability calculations. It never generates the study's predictions. The [project notice](../NOTICE) records upstream authorship, changes and the separate attribution for the [QArena BB72 circuits](../third_party/qarena/README.md).

Use in-process Python callbacks only for trusted code. To work with an external decoder author, follow the [panel workflow](PANELS.md) and share only the public inputs. Keep evaluator records and seeds private during scoring.

## What you can verify

The [fresh confirmation](../confirmation/README.md) includes seeds and shot-level outputs for all 18 main settings. Run `python confirmation/check.py` with NumPy and SciPy to recompute the public GF headline. The private checkpoints discussed below belong to the separate archived study.

| Question | How to check |
|---|---|
| Does the installation work? | Follow the [installation guide](INSTALL.md), then run `qedo demo`. The three-bit example enumerates all eight fault patterns and has exact LER 1.8176%. |
| How is the implementation tested? | The [validation notes](VALIDATION.md) cover small-model probabilities, reference and accelerated computations, frame order, predictor isolation and checkpoint checks. See [contributing](../CONTRIBUTING.md) for test commands. |
| Can I recompute the published intervals? | Run `python results/reproduce.py --check` from the repository root. It checks published counts, interval calculations and the generated summary for all 160 rows. |
| Can I regenerate the archived predictions and marks? | The [full replay](REANALYSIS.md) requires private shot-level checkpoints. The repository includes circuit definitions and aggregate results. |

## Scope and limits

- **Platform.** The supported setup uses Python 3.12 on Linux x86-64, including Ubuntu on WSL2. A source build needs C++17, SSE4.2 and POPCNT. See the [installation requirements](INSTALL.md).
- **Model.** The package accepts compatible Stim detector error models with 1–12 logical observables. One wrong bit fails a block. A change in noise, circuit or available decoder information can change the bound.
- **Numerics.** The [mathematical argument](PROOF.md) assumes real arithmetic. The implementation uses extended precision, numerical guards and small examples with exact answers. Rounding errors have no formal guarantee.
- **Statistical scope.** The [29-setting study](../results/README.md) reanalyzes archived trials. Independent confirmation requires fixing the decoder, circuit, sample size, audit settings and confidence allocation before drawing fresh trials.
- **Timing.** The study reports decoder and evaluator costs separately. The [timing table](../results/timing.csv) includes measurements from different machines. Compare costs across machines cautiously.
