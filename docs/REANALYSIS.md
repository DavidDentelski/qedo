# Public GF reanalysis

These scripts are for the local archive owner. The wheel, examples and ordinary audit commands work independently. The public [results](../results/README.md) include a separate script for checking the aggregates without these records. Study code lives in the repository and the QEC Audit source archive. Use Linux or WSL, an owner-only directory on a native Linux filesystem and the pinned environment described in [Installation](INSTALL.md). Install the study extra for the figures.

## Scope

The [main grid](../study/plans/main.csv) has nine surface-code settings and nine XYZ color-code settings. Both codes have nominal distance 5. Their circuit distances are 5 and 3, respectively. See the [glossary](GLOSSARY.md) for the noise models and the roles of donors, triggers and held-out decoders.

| Settings | Draws | Archived public comparison |
|---|---:|---|
| Main surface and XYZ color | 6,130,000 | GF-all (`GF256` in the data) |
| BB72 | 55,000 | GF-default against the stored Split arm |
| Other secondary | 253,000 | None |

Both unmodified public configurations run on every original draw. Gross is deferred. The archive adapter reads the old GF field only to check historical trigger provenance. It never promotes that field into a prediction or reference. The plans contain seed digests. The replay reads the actual seeds from the validated checkpoints.

The 47 distributed files are checked against `study/plans/circuits.json`. The [BB72 files](../third_party/qarena/README.md) have attribution comments added after the replay. The original exact-input manifest is preserved as `study/plans/replay-circuits.json`. Its SHA-256 is the `circuits_sha256` field in the results provenance. The older `archived-circuits.json` separately verifies the rounded Stim display text used by the initial study.

## Preflight only

Run from the source root. Set `OLD` to the original confirmation directory with its manifest and raw batches. Choose a new private `WORK` outside that directory and outside the repository. Set `QEC_GF_PYTHON` to use a separate pinned environment if desired. Use the same interpreter and import path through calibration and replay.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OLD=/path/to/runs/confirmation
export WORK="$HOME/qec-public-gf-v1"
mkdir -p "$WORK"
python study/archive.py "$OLD" "$WORK/inventory"
python study/align.py "$OLD" "$WORK/inventory" "$WORK/alignment" --workers 4
python study/calibrate.py "$OLD" "$WORK/inventory" "$WORK/pilot"
python study/budget.py "$WORK/inventory" "$WORK/pilot" "$WORK"
python study/run.py "$OLD" "$WORK/inventory" "$WORK/pilot" "$WORK/smoke"
python study/run.py "$OLD" "$WORK/inventory" "$WORK/pilot" "$WORK/smoke"
python study/report.py "$OLD" "$WORK/inventory" "$WORK/smoke" "$WORK/smoke-report"
```

Use a fresh pilot, smoke and replay directory for this version. The input-only check regenerates every archived batch and exits on any alignment failure. Circuit files retain the exact probabilities used by the original model builder. The archived display hashes remain separate because the original Stim display rounded some gate arguments. The smoke set includes two affected Z-biased batches and a first batch with only one active basis.

The two identical smoke calls process five fixed batches and verify that the second invocation resumes. Reports in smoke mode are rejected by the reference scorer. Calibration and replay regenerate archived inputs only. They preserve basis, sampling streams, batches, faults and audit uniforms. On main settings the public detector matrices are compared bit for bit. Secondary settings retain truth, basis and sparse historical path anchors. The archive has convergence counts by batch. The replay also saves new flags per shot.

## Full mode

A separate explicit `--full` option on `study/run.py` takes the verified smoke directory as its value. Supply a **different, empty output directory** as the fourth positional argument. Neither installation nor the preflight commands select this mode. The default worker count is two. Set `--workers` up to 12 and adjust `--memory-mb` to the available memory. The scheduler estimates peak usage from pilot records. This is a scheduling budget and actual usage can vary.

Place an empty file named `PAUSE` in the output directory to stop after current batches. Remove that file and repeat the identical command to resume. A run locks the source hashes, plans, predictor build, interpreter and audit implementation. After completion, run `study/report.py` with the completed run and a new report directory. Freeze predictions before granting access to private files. Share only the contents of `public/` with a candidate decoder.

## Evidence and interpretation

- Main binary triggers combine GF-default, Tesseract, BP+OSD-4 and applicable matching decoders. GF-all and BP+OSD-0 are held out. Reuse only aligned stable donor marks. Remove legacy-only triggers and audit new GF-default failures.
- Secondary arms receive direct audits. Within a shot, share a result only for the identical wrong logical frame. Pair each other decoder with the GF-default marking event.
- The comparator for achievable gain is GF-default, reversed to GF-all for the default row. A block fails on any wrong observable. The target is strictly below 5% relative LER reduction.
- Each headroom endpoint receives 0.05 divided by twice the row count, or 0.00015625 for 160 rows. Each paired contrast splits that endpoint again. Separate binomial limits use the same endpoint budget. LER limits, signed gains and the conventional comparison are diagnostic. The simultaneous claim concerns the two prespecified headroom endpoints per row. A null gain lower endpoint indicates an unbounded lower limit. Inspect inconsistent brackets and keep unresolved rows.
- This is a reanalysis. Independent confirmation needs fresh seeds.

## Output

The run manifest records predictor provenance, source hashes, settings and parameters. Checkpoints preserve public frames, convergence, packed syndromes, alignment digests and new evidence. The report contains a reference index, input circuits, private references, other decoder frames, interval and timing tables, mismatches, checksums and two figures. Decoder CPU time excludes setup. Evaluator time includes input checks and new audits. Reused searches incur no new audit charge. The original non-GF decoding costs come from the archived batches. Blank historical flags mean unavailable.

Keep the original run, inventory, calibration and replay folders together. The report contains aggregate results and the data for fast scoring. Full path verification also needs the private original checkpoints.
