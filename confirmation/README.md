# Independent confirmation with fresh seeds

**Publication timing.** The plan and seeds first appeared publicly [in the same commit as the results](https://github.com/DavidDentelski/qec-audit/commit/fb8ddbc8d37d4f1ed4a81cbacc8a98f0c6c3a823), so the public record cannot establish that the seeds were fixed before this run.

[Results](RESULTS.md) · [All 108 comparisons](intervals.csv) · [Plan and seeds](plan.json) · [Raw outputs](raw/) · [Checksums](SHA256SUMS)

This run repeats the 18 main settings with 6,130,000 new simulated shots. It uses the same circuits and shot counts as the [archived study](../results/README.md). The random draws are independent. The two studies share code, models and analysis methods. These public trials are now available for exploration. Use fresh trials to confirm any decoder tuned on them.

## Check the headline

Run this from the repository root in an environment with NumPy and SciPy. No cloud account, compiler or decoder installation is needed.

```bash
python confirmation/check.py
```

The script checks every raw file against its digest, reconstructs the audit triggers and recomputes the two public decoders’ paired and separate upper limits from individual trials.

## Verify all rows

After [installing QEDO](../docs/INSTALL.md), use the following commands. The first reproduces all 108 rows and the results page. The second also regenerates every fault path, syndrome, frame label and audit uniform and checks all 21,940 input batches against their saved digests.

```bash
python confirmation/verify.py
python confirmation/verify.py --inputs --workers 4
```

## Protocol

The [plan](plan.json) fixes the new seeds, 27 circuit hashes, settings, decoder panel and confidence allocations. The [run record](run.json) binds the plan and runner by the SHA-256 digest of their concatenated bytes. The smoke test uses an unrelated seed and separate output. The fresh trials were generated on Linux x86-64 using Python 3.12. The published seeds allow anyone to reconstruct the inputs.

- XYZ color uses the Z basis. The surface code selects X or Z uniformly per shot. Each setting has separate random streams for basis selection, faults and audit uniforms, indexed by batch.
- Both predictions use unmodified Guided Frontier v1.0.0 in an isolated process. A nonconverged prediction gets frame zero. A separate QEDO evaluator performs the audit with primary width 8,192.
- GF-default, Tesseract, BP+OSD-4 and both applicable matching decoders trigger audits on their failures. GF-all and BP+OSD-0 are held out. The data files and generated tables label GF-all as `GF256`. For these one-bit shots, every wrong prediction on the same shot has the same frame. A decoder receives a mark only if it failed and the shot was marked.
- Each improvement endpoint receives a tail probability of `0.05 / 216` across 108 comparisons. The columns prefixed with `archive_` repeat calculations on these fresh shots using `0.05 / 320` for comparison with the original study. Separate binomial bounds are diagnostic. The target is a strict upper bound below 5% relative LER reduction.

## Read one shot

Each NumPy file contains `bits` in original shot order and `inputs`, one 32-byte SHA-256 digest per batch. The digest covers the random uniforms and, by basis, the row indices, sparse fault column indices and offsets, detector readings and true frames. See `inputs()` in [run.py](run.py) for the exact serialization.

```python
import numpy as np

with np.load("confirmation/raw/s5_v_3.npz", allow_pickle=False) as data:
    rows = np.unpackbits(data["bits"], axis=1, bitorder="little")
truth, default, gf256, marked = rows[:, [1, 2, 3, 16]].T
print("GF256 unmarked failures", ((gf256 != truth) & (marked == 0)).sum())
```

| Bit positions | Meaning in column order |
|---|---|
| 0–1 | Basis (0 for X, 1 for Z), true logical bit |
| 2–6 | GF-default, GF256, Tesseract, BP+OSD-4, BP+OSD-0 predictions |
| 7–8 | MWPM and correlated MWPM predictions, unused zeros for XYZ |
| 9–10 | GF-default and GF256 convergence |
| 11–13 | Tesseract low confidence, BP convergence for order 4 and order 0 |
| 14–17 | Audit trigger, primary mark, final pooled mark, regional search used |
| 18–23 | Zero padding |

## Rerun the simulation

After installing the extra decoder packages below, choose your own integer seed to check randomly selected batches. For example, this command re-decodes and re-audits two batches per setting (36 total) and verifies all input digests.

```bash
python confirmation/verify.py --sample 2 --sample-seed 73129 --workers 4
```

The verifier prints the zero-based batch IDs before starting. Within each setting it ranks batches by SHA-256 of the ASCII string `seed:setting:batch` and takes the requested number without replacement. The selection seed only chooses batches. The simulation seeds and published data stay fixed. Use `--spot` instead for the first batch of every setting.

For decoder execution, install the extra packages listed in [plan.json](plan.json) in the activated audit environment. The frozen runner checks those exact versions, including `qec-decoder-audit==0.3.0b1`, the package's name before it became QEDO. Rerunning the decoders therefore needs that release, from commit `e8bd7e0`. Verifying the published outputs works with the current package. The Tesseract version is a development build. To check the first batch of every setting, add `--spot` to the input verification command. To repeat the entire study, choose a new local output folder with enough space. This is a substantial CPU job.

```bash
python -m pip install pymatching==2.4.0 ldpc==2.4.1 sinter==1.16.0 tesseract-decoder==0.1.1.dev20261214041958
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python confirmation/run.py run "$HOME/qec-fresh-repeat" --workers 4
python confirmation/verify.py --raw-dir "$HOME/qec-fresh-repeat" --inputs --workers 4
```

Rerunning the same command in the same environment checks and reuses completed groups. Repeating these public seeds tests reproducibility. A new confirmation would need independent seeds.
