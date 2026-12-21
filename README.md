# QEC Audit

**How much could a better decoder reduce my logical error rate?**

QEC Audit estimates an upper confidence bound on that improvement for a fixed decoder and noisy Stim circuit. It scores the entire logical frame. One wrong bit fails the block.

A 5% bound is **relative**. If your decoder fails on 1% of trials, a 5% relative reduction would bring that rate to 0.95%. A wide bound leaves the question open.

**Research beta 0.3.0b1** · Python 3.12 · Linux x86-64 and WSL2 · [AGPL-3.0-only](LICENSE)

[Five-minute tutorial](docs/QUICKSTART.md) · [Benchmark results](results/README.md) · [Python API](docs/API.md) · [How the audit works](docs/PROOF.md)

## Install

From the repository root or the extracted offline kit, run one command in Linux or Ubuntu on WSL2.

```bash
bash install.sh
```

The installer creates an isolated environment and runs the self-test. The source build needs Git, a C++17 compiler and Python development headers. The offline kit includes compiled wheels. Both need CPython 3.12 with venv, SSE4.2 and POPCNT. See [installation help](docs/INSTALL.md) for platform details.

## Try it in five minutes

```bash
source "$HOME/.local/share/qec-audit/0.3.0b1/bin/activate"
qec-audit demo
qec-audit run examples/repetition.stim --shots 10000 --seed 17
```

The demo checks all eight fault patterns in a repetition code. The exact block error rate is **1.8176%** for both public GF configurations. The second command samples the circuit and reports an audit bound. Look for the upper bound and the number of unmarked failures. The [tutorial](docs/QUICKSTART.md) walks through both outputs.

## Audit your decoder

```python
import numpy as np
import qec_audit as qa

def majority(rows):
    # For the included three-bit repetition circuit only.
    return np.logical_and(rows[:, 0] == 1, rows[:, 1] == 0)

result = qa.audit("examples/repetition.stim", majority, shots=10_000, seed=17)
print(result.summary())
```

Your function receives a binary matrix with one detector row per shot. Return an integer frame per row or a binary matrix with one column per observable. Observable zero is the least significant bit. Keep the decision rule fixed.

| Goal | Where to start |
|---|---|
| Run unmodified Guided Frontier | [Default GF and GF256](examples/public_gf.py) |
| Connect a Python decoder | [Callback example](examples/custom_decoder.py) |
| Compare decoders on the same trials | [Reusable panel example](examples/reusable_panel.py) |
| Give an external decoder only public inputs | [Separate prediction and scoring](docs/PANELS.md) |
| Check the reported bounds from counts | [Reproduce the tables and figures](results/README.md) |

## What is being measured?

The built-in `gf` uses [Guided Frontier v1.0.0](https://gitlab.inria.fr/leverrie/guided-frontier) with its public defaults. `gf256` is a second public configuration. Both run in an isolated process, without access through the prediction interface to simulated faults, logical answers or audit uniforms. Every nonconverged shot gets a zero frame and is reported. A separate instrumented evaluator audits failures.

The default one-sided confidence is 95% for one fixed evaluation. Select the decoder, circuit, width, shot count and confidence allocation in advance. Use fresh data for confirmation after tuning. Zero failures leave the relative improvement unresolved. The current implementation supports compatible Stim detector error models with 1–12 logical observables. A direct audit needs simulated fault histories. Hardware syndromes alone are insufficient.

## Results on archived trials

Across 18 main settings, the paired audit put the upper limit on relative LER reduction below 5% in **18/18 for GF256** and **12/18 for GF-default**. Separate binomial bounds passed in **0/18** for each decoder with the same trials and confidence allocation. On the 12-logical-qubit BB72 code both settings remain unresolved for both decoders.

![Paired and separate upper bounds for public GF on the same trials](results/main-bounds.png)

The [29-setting reanalysis](results/README.md) covers 6,438,000 archived draws. Recalculate all 160 rows with `python results/reproduce.py --check` after installation. The [archive guide](docs/REANALYSIS.md) covers full replay for archive owners. Independent confirmation requires fresh seeds.

## Author and citation

**David Dentelski** · [ORCID 0000-0003-1845-4783](https://orcid.org/0000-0003-1845-4783) · [Daviddentelski@gmail.com](mailto:Daviddentelski@gmail.com)

Please cite [QEC Audit](CITATION.cff) and the decoders you use. Anthony Leverrier (Inria, COSMIQ) developed Guided Frontier. [NOTICE](NOTICE) describes the adaptations to the audit evaluator and lists upstream credits.

The four [BB72 circuits](third_party/qarena/README.md) are adapted from QArena and retain their [Apache 2.0 license](third_party/qarena/LICENSE). QEC Audit generated the reported trials independently.

## Research and feedback

See the [mathematical argument](docs/PROOF.md), [multi-bit extension](docs/FRAME_PROOF.md), [validation](docs/VALIDATION.md), [change log](CHANGELOG.md) and [testing guide](CONTRIBUTING.md).
