# Changes

## Unreleased

- `qa.audit(circuit, decoder, second="gfr", shots=...)` (command line: `--second`) runs a second decoder on the same shots and reports how much the first one can improve at least (`Result.lower`), next to the existing upper bound. It uses the paired limits of the paper. `qa.improvement_floor` computes the limit from counts, and scoring predictions on a panel reports it too.

- Every audit now reports a lower confidence bound on the best possible logical error rate, valid for any decoder (`Result.optimal_lower`, `qa.lower_bound`). Leave the decoder out to get it for a circuit alone. Marks and upper bounds are unchanged. See [API](docs/API.md#lower-bounds).

## 0.7.1

- Added the paper, [arXiv:2612.45429](https://arxiv.org/abs/2612.45429), to the README and the citation file.

- Prepared the package for PyPI. Guided Frontier is not on PyPI, so it is no longer a listed dependency: `install.sh` and the offline kit still install the pinned release, and without it the `gf` and `gf256` decoders stop with the command that installs it. The audit and all results are unchanged.

- Added the qubit-loss audit of the paper (Table IV) to `paper/`: circuits, counts and scripts. The QEDO package did not change. See [paper/README.md](paper/README.md#qubit-loss).

- Corrected the `qubits` column of `paper/data/campaign.csv` for the surface-code operations. It held Stim's highest qubit index plus one instead of the number of qubits used. No other value changed.

## 0.7.0

- Built-in decoders by name: `cm` (correlated matching), `bposd`, `relay-bp` and `tesseract` with the paper's settings, each behind an optional extra (`qedo[bposd]`, `qedo[relay]`, `qedo[tesseract]`, or `qedo[decoders]` for all), and `gfr`, a Guided Frontier variant included with QEDO that rechecks uncertain shots on the joint model. `qa.decoder(name, circuit)` returns any of them as a function. Each loads only when named. For `bposd`, `relay-bp` and `tesseract`, `decoder_args` (command line: `--decoder-arg KEY=VALUE`) passes your own constructor arguments in place of the paper's settings; results and checkpoints record them. The `gf`, `gf256` and `pymatching` paths, their results and existing checkpoints are unchanged. See [API](docs/API.md#built-in-decoders).

- Corrected the headroom floors in `paper/data/ladder.csv`. They treated the number of failures shared with GF256 as fixed and were too high; they now use the same limits as the toric test. Shot sets are cut at the 300th GF256 failure, so all ladder bounds and the intervals on R* are valid under the stopping rule, and rotated surface d = 9 uses one shot set for all decoders. Only `paper/` changed; the QEDO package was not affected. See [paper/README.md](paper/README.md#statistics).

## 0.6.1

- Added `paper/` with the circuits, data and scripts behind every figure and table of the paper. See [paper/README.md](paper/README.md).

- `QEDO_SHARE_AUDIT=1` (Linux, opt-in) forks the audit workers from one evaluator model instead of building one per worker. On four archived BB90 and Gross failures with four workers, peak memory fell by 72%. It covers the shared public-GF path and `audit_failures`; other cases, including the exclusive model, keep separate builds. The search and the marks are unchanged. See [API](docs/API.md).

## 0.6.0b1

- `exclusive=True` (command line: `--exclusive`) audits mutually exclusive outcomes: each Pauli or depolarizing channel target and each `E`/`ELSE_CORRELATED_ERROR` chain is one group, sampled and searched as a whole. This covers noise that Stim's detector error model cannot represent exactly, such as `PAULI_CHANNEL_2` and `ELSE_CORRELATED_ERROR`. The default binary audit is unchanged. See [API](docs/API.md#mutually-exclusive-outcomes).

- Documented noise that changes from shot to shot, such as heralded loss: audit each configuration's circuit with `exclusive=True` and add the counts, or audit one averaged circuit when the decoder is not told the configuration. No code changes. See [API](docs/API.md#noise-that-changes-from-shot-to-shot).

- Faults with effective probability exactly 0.5 are accepted. Earlier versions rejected such models, for example from `X_ERROR(0.5)`; probabilities above 0.5 are still rejected.

- Trimmed the native audit evaluator by removing older standalone decoders and unused private bindings. The public Python API and the separate Guided Frontier v1.0.0 predictor are unchanged. Finish existing checkpointed runs with the build that created them. QEDO checks the evaluator binary when resuming.

- `qa.audit(circuit, failures=...)` audits failures sampled and decoded outside QEDO. Give the shot count and, for each failed shot, its syndrome, the faults that fired (from Stim's `return_errors=True`), the true logical flips and the decoder's guess. QEDO maps Stim's faults to its own, checks that they reproduce each syndrome and truth, and draws the marking uniforms itself. The standard call with a decoder is unchanged. See `examples/offline_decoder.py` and `Auditor.audit_failures`.

## 0.5.0b1

- With public GF and several workers, one decoder is built and shared by all workers instead of one copy each, and each failure is audited as its own job. Repeated syndromes are decoded once. Draws, predictions, marks and counts are unchanged; `share_decoder=False` or `--no-share-decoder` restores one copy per worker.

## 0.4.0b1

- Renamed to QEDO (Quantum Error-correction Decoder Optimality), version 0.4.0b1. The package is `qedo`, the command `qedo` and the distribution `qedo`. `import qec_audit`, the `qec-audit` command and the old environment variable names still work. The repository moved to github.com/DavidDentelski/qedo; old links redirect.
- Published independent confirmation on the 18 main settings with fresh seeds, shot-level outputs, 108 comparisons and verification scripts.
- Published a blind toric-code check against the exact optimal error rate, with a re-audit by the public package.
- Clarified circuit distances, limits of the archived study and the separation between public prediction and evaluation. Added a glossary, a worked proof example and a public engineering review.
- Reduced peak memory by 62–73% on four fixed fault-path reconstruction tests. The evaluator now checks path indices for overflow. Regression tests cover shared paths, memory reclamation and regional audit decisions. Public Guided Frontier is unchanged.
- Paired compatible search branches, reused block scores and removed unused evaluator tables. Compared with `0bc8021`, four fixed stress tests used 21–28% less audit CPU time, 13–15% less peak evaluator memory and 5–6% less peak worker memory. Fault paths and audit decisions matched exactly. Added regression tests for model construction, pruning and tie-breaking.

## 0.3.0b1

- Added one-command installation, an archive-free exact demonstration and tutorials for public GF, callbacks and reusable panels.
- Included aggregate reanalysis counts, statistical checks and scripts to reproduce the figures.
- Added an automated Linux test workflow and release privacy checks.

## 0.3.0a2

- Preserved exact Stim probabilities through saving, prediction and scoring.
- Checked all 31,840 input batches and handled idle bases during memory reporting.

## 0.3.0a1

- Replaced the historical prediction rule with public Guided Frontier v1.0.0 in an isolated process.
- Added convergence flags, versioned references and frame-specific evidence. Earlier references and private panels are incompatible.
