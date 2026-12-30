# QEDO

**Quantum Error-correction Decoder Optimality.** Formerly QEC Audit; `import qec_audit` and the `qec-audit` command still work.

[![Linux checks](https://github.com/DavidDentelski/qedo/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/DavidDentelski/qedo/actions/workflows/tests.yml)

**How much could a better decoder reduce my logical error rate?**

QEDO puts an upper confidence bound on how much a better decoder could reduce your **logical error rate (LER)** on a fixed noisy Stim circuit. Both decoders must have the same information. One wrong logical bit fails the whole block.

A 5% bound is **relative**. If your decoder fails on 1% of trials, a 5% relative reduction would bring that rate to 0.95%. A wide bound leaves the question open.

**Research beta 0.7.1** · Python 3.12 · Linux x86-64 and WSL2 · [AGPL-3.0-only](LICENSE)

[Paper](https://arxiv.org/abs/2612.45429) · [Getting started](docs/QUICKSTART.md) · [Benchmark results](results/README.md) · [Paper data](paper/README.md) · [Python API](docs/API.md) · [Glossary](docs/GLOSSARY.md) · [How the audit works](docs/PROOF.md)

## Getting started

Use Linux x86-64 or Ubuntu on WSL2 with Python 3.12, venv, Python development headers, Git and a C++17 compiler. The CPU needs SSE4.2 and POPCNT. See the [Ubuntu setup instructions](docs/INSTALL.md) for prerequisites.

```bash
git clone https://github.com/DavidDentelski/qedo.git
cd qedo
bash install.sh
source "$HOME/.local/share/qedo/0.7.1/bin/activate"
qedo demo
```

The installer creates an isolated environment and runs the self-test. The demo enumerates all eight fault patterns of a three-bit repetition code. It runs two configurations of unmodified Guided Frontier (GF). **GF-default** uses the public defaults. **GF-all** targets all detectors on every circuit, turns off screening and uses a search width of 256. Its identifier in the code, data and command line is `gf256`. Both should report an exact block error rate of **1.8176%**. No private data or cloud account is needed.

### Run your first audit

Different faults can produce the same detector readings but require different logical answers. Even the best decoder must sometimes guess wrong. The audit uses simulated fault histories to count a subset of your decoder's failures as **marked**. The probability of a mark is a lower bound on the best possible LER. That lets us bound possible improvement from the fraction of failures left unmarked. A mark says nothing conclusive about whether one particular error could be fixed.

```bash
qedo run examples/repetition.stim --decoder gf --shots 10000 --seed 17
```

In our test run, 174 of 10,000 shots failed. The audit marked all 174, giving a one-sided 95% upper bound of **1.71% on the possible relative reduction in logical error rate**. The [walkthrough](docs/QUICKSTART.md) explains why the bound stays above zero and how to try your own decoder.

## Audit your decoder

Everything goes through one call, `qa.audit`. It samples the shots, runs the decoder and audits its failures. There are three questions you can ask:

```python
import qedo as qa

# 1. How much can my decoder improve, at most?
r = qa.audit("memory.stim", "bposd", shots=100_000, seed=17)
print(r.upper)

# 2. And at least? Add a second decoder. It runs on the same shots.
r = qa.audit("memory.stim", "bposd", second="gfr", shots=100_000, seed=17)
print(r.lower, r.upper)

# 3. Which logical error rate can no decoder beat? Leave the decoder out.
r = qa.audit("memory.stim", shots=100_000, seed=17)
print(r.optimal_lower)
```

The same from the command line:

```bash
qedo run memory.stim --decoder bposd --shots 100000 --seed 17
qedo run memory.stim --decoder bposd --second gfr --shots 100000 --seed 17
qedo run memory.stim --shots 100000 --seed 17
```

| Result | Meaning |
|---|---|
| `r.upper` | No decoder can reduce your decoder's LER by more than this fraction |
| `r.lower` | A better decoder can reduce it by at least this fraction, because the second decoder already does. It is 0 if the second decoder is not clearly better |
| `r.optimal_lower` | No decoder can reach an LER below this on your circuit. Every audit reports it |

Each is its own one-sided 95% bound. `print(r.summary())` shows them all. See [the API](docs/API.md#lower-bounds) for details.

### Your own decoder

Both `decoder` and `second` can be a [built-in name](#built-in-decoders) or your own function:

```python
import numpy as np
import qedo as qa

def majority(rows):
    # For the included three-bit repetition circuit only.
    return np.logical_and(rows[:, 0] == 1, rows[:, 1] == 0)

result = qa.audit("examples/repetition.stim", majority, shots=10_000, seed=17)
print(result.summary())
```

Your function receives a binary matrix with one detector row per shot. Return an integer frame per row or a binary matrix with one column per observable. Observable zero is the least significant bit. Keep the decision rule fixed.

| Goal | Where to start |
|---|---|
| Run unmodified Guided Frontier | [GF-default and GF-all](examples/public_gf.py) |
| Connect a Python decoder | [Callback example](examples/custom_decoder.py) |
| Decode outside QEDO and give only the failures | [Failures example](examples/offline_decoder.py) and [format](docs/API.md#failures-from-your-own-decoding) |
| Save trials and reuse them for several decoders | [Reusable panel example](examples/reusable_panel.py) |
| Give an external decoder only public inputs | [Separate prediction and scoring](docs/PANELS.md) |
| Check the reported bounds from counts | [Reproduce the tables and figures](results/README.md) |

### Built-in decoders

To audit a standard decoder you do not need to write one. Pass its name:

```python
result = qa.audit("memory.stim", decoder="bposd", shots=10_000, seed=17)
```

```powershell
qedo run memory.stim --decoder bposd --shots 10000 --seed 17
```

| Name | Decoder | Install |
|---|---|---|
| `gf`, `gf256` | Guided Frontier v1.0.0, default and wide search | included |
| `gfr` | Guided Frontier with a joint recheck of uncertain shots | included |
| `pymatching` | Minimum-weight matching | `pip install "qedo[matching]"` |
| `cm` | Correlated matching (PyMatching) | `pip install "qedo[matching]"` |
| `bposd` | BP+OSD-CS, order 4 (ldpc) | `pip install "qedo[bposd]"` |
| `relay-bp` | Relay-BP, 50 sets (relay-bp) | `pip install "qedo[relay]"` |
| `tesseract` | Tesseract, beam 3 | `pip install "qedo[tesseract]"` |

`pip install "qedo[decoders]"` installs all of them. Without arguments each uses the settings of the QEDO paper, listed in the [API](docs/API.md#built-in-decoders). For `bposd`, `relay-bp` and `tesseract` you can pass your own constructor arguments instead, exactly as in your own code; the package's defaults fill in the rest:

```python
qa.audit("memory.stim", decoder="bposd", shots=10_000, seed=17,
         decoder_args={"max_iter": 100, "osd_method": "osd_cs", "osd_order": 10})
```

```powershell
qedo run memory.stim --decoder bposd --shots 10000 --seed 17 --decoder-arg max_iter=100 --decoder-arg osd_method=osd_cs --decoder-arg osd_order=10
```

Matching needs a circuit whose errors decompose into edges, such as a surface code. `qa.decoder(name, circuit)` returns the same decoder as a plain function for your own sampling or for `failures=`.

For noise with mutually exclusive outcomes, such as `PAULI_CHANNEL_2` or `ELSE_CORRELATED_ERROR`, pass `exclusive=True` (or `--exclusive`). See [the API](docs/API.md#mutually-exclusive-outcomes).

## What is being measured?

The commands `--decoder gf` (GF-default) and `--decoder gf256` (GF-all) run [Guided Frontier v1.0.0](https://gitlab.inria.fr/leverrie/guided-frontier) in an isolated process. The prediction interface supplies the circuit, basis when applicable, and detector readings. A separate evaluator uses the fault histories, true logical answers and random numbers for marking. Every nonconverged shot gets a zero frame and is reported. The [engineering review](docs/ENGINEERING_REVIEW.md) describes the two components and their limits.

The default one-sided confidence is 95% for one fixed evaluation. Select the decoder, circuit, width, shot count and confidence allocation in advance. Use fresh data for confirmation after tuning. Zero failures leave the relative improvement unresolved. The current implementation supports compatible Stim detector error models with 1–12 logical observables. A direct audit needs simulated fault histories. Hardware syndromes alone are insufficient.

### Audit cost

The audit runs only on failures. At the default width 8,192, with 300 failures per setting at p = 0.3% and one core per audit:

| Circuit | Audit CPU per shot | Peak evaluator memory |
|---|---:|---:|
| Surface code, d = 9 | 0.06 ms | 0.2 GiB |
| XYZ color code, d = 9 | 1.8 ms | 0.2 GiB |
| BB72 | 1.5 ms | 0.3 GiB |

The heaviest audits, on large operation circuits such as distance-7 merge/split, take under a minute of CPU and about 1.4 GiB including the public decoder. With several workers, the public decoder is built once and shared by all of them: a BB72 run with 8 workers peaks at about 2.5 GiB in total. At width 131,072 the heaviest audits we ran stayed under 0.4 GiB.

## Fresh confirmation with public shot-level outputs

On **6,130,000 new trials** across the same 18 nominal-distance-5 settings, the paired upper bound fell below 5% for **GF-all in 18/18** and **GF-default in 12/18**. Separate binomial bounds passed in **0/18** for each. The surface circuits have distance 5 and the XYZ color circuits have distance 3.

Run `python confirmation/check.py` with NumPy and SciPy to check the headline from individual shots. The [fresh results](confirmation/RESULTS.md), [seeds and protocol](confirmation/README.md) and [raw outputs](confirmation/raw/) are public. The 108 fresh comparisons use their own confidence allocation. Repeating the calculation with the archived allocation gives the same pass counts.

## Check against the exact optimum

On the rotated toric code at d = 4 and 6 with perfect syndromes, the exact optimal error rate can be computed. A [blind study](toric/README.md) froze the bounds for two decoders before that computation. All four brackets contained the true headroom. For a union-find decoder (UIUF) the true headroom was 9.98% at d = 4 and about 40.6% at d = 6, and the upper bounds were 11.8% and 44.6%. The public package reproduces every mark of that study. Run `python toric/inspect_results.py` with NumPy and SciPy to check it.

## Results on archived trials

The 18 main settings all used **nominal code distance 5**. The nine surface-code settings had circuit distance 5. The nine XYZ color-code settings had **circuit distance 3**. The [glossary](docs/GLOSSARY.md#codes-and-noise) explains the distinction.

How often did the upper bound on possible relative LER reduction fall below 5%? Both methods used the same trials and confidence allocation.

| Public decoder | Paired bound | Separate binomial bounds |
|---|---:|---:|
| GF-all | **18/18** | 0/18 |
| GF-default | **12/18** | 0/18 |

Pairing uses the fact that every marked shot counted for a decoder is also one of its failures. The separate method bounds the failure rate from above and the mark rate from below, discarding information about that overlap.

**At nominal distances 7 and 9 and on BB72**, 15 of 16 comparisons were unresolved, including both configurations on both BB72 settings. On Superdense d7, the simultaneous confidence bound indicates that GF-all cut GF-default's logical error rate by **at least 13.18%**.

![Paired and separate upper bounds for public GF on the same trials](results/main-bounds.png)

The [29-setting reanalysis](results/README.md) covers 6,438,000 archived draws. The study split its 5% error budget across two endpoints for each of 160 comparisons.

**What you can check.** After installation, run `python results/reproduce.py --check` to verify all 160 rows from published aggregate counts. The [archived replay](docs/REANALYSIS.md) requires private checkpoints. The [fresh confirmation](confirmation/README.md) covers the 18 main settings independently.

## Author and citation

**David Dentelski** · [ORCID 0000-0003-1845-4783](https://orcid.org/0000-0003-1845-4783) · [Daviddentelski@gmail.com](mailto:Daviddentelski@gmail.com)

Please cite the QEDO paper ([Dentelski 2026](https://arxiv.org/abs/2612.45429), [citation file](CITATION.cff)) and the decoders you use. Anthony Leverrier (Inria, COSMIQ) developed Guided Frontier ([Leverrier 2026](https://arxiv.org/abs/2612.15295)), which builds on the Frontier decoder ([Leverrier and Urbanke 2026](https://arxiv.org/abs/2606.20513)). QEDO uses it in two ways: unmodified, as the GF-default and GF-all decoders, and adapted, as the audit's search for competing fault explanations. The audit relies on a property of Guided Frontier: retained fault patterns keep their exact probabilities, so their sums are lower bounds on the true class probabilities. If you use the audit, please also cite the Guided Frontier paper. [NOTICE](NOTICE) describes the adaptations to the audit evaluator and lists upstream credits. The [proof](docs/PROOF.md#credits-and-precedents) lists precedents for the bound itself.

The four [BB72 circuits](third_party/qarena/README.md) are adapted from QArena and retain their [Apache 2.0 license](third_party/qarena/LICENSE). QEDO generated the reported trials independently.

## Research and feedback

Found a problem? [Open an issue](https://github.com/DavidDentelski/qedo/issues/new) with a minimal public example. The [testing guide](CONTRIBUTING.md) lists useful details and what to keep private.

See the [mathematical argument](docs/PROOF.md), [multi-bit extension](docs/FRAME_PROOF.md), [validation](docs/VALIDATION.md) and [change log](CHANGELOG.md).
