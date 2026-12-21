# A five-minute audit

Start in the repository or extracted kit after [installing](INSTALL.md). The examples use a three-bit repetition circuit with an independent bit-flip probability of 8% on each bit.

```bash
source "$HOME/.local/share/qec-audit/0.3.0b1/bin/activate"
qec-audit demo
```

## 1. Read the result

The demo enumerates eight possible error patterns. Majority decoding fails when at least two bits flip. Its exact logical error rate is `3 × 0.08² × 0.92 + 0.08³ = 1.8176%`. Each pattern is weighted by its probability. Four failing patterns out of eight do not give a 50% logical error rate.

The demo then gives a **separate example** of inference on independent trials. If an audit marks all 66 observed failures in a fixed sample, the one-sided 95% upper limit on relative improvement is about 4.44%. The enumeration itself is deterministic.

```bash
qec-audit run examples/repetition.stim --decoder gf --shots 10000 --seed 17
```

| Output | Interpretation |
|---|---|
| LER | Fraction of complete frames with any wrong logical bit |
| Marked | Failures counted by the audit's probability rule |
| Unmarked | Failures that still contribute to the observed upper estimate |
| Upper bound | Maximum relative reduction supported by the one-sided confidence procedure |
| Unresolved | Insufficient evidence to put the bound below the target |

A mark is part of an aggregate statistical argument. It cannot identify an individually uncorrectable shot. For a machine-readable result add `--json`.

## 2. Compare public decoder predictions

```bash
python examples/public_gf.py
```

This sends the four possible detector rows to the two pinned public decoders. Each should return frames `[0, 0, 1, 0]`. Use `--decoder gf256` on the run command to audit the smaller configuration. The audit width is independent of the prediction setting.

## 3. Try a custom decoder

```bash
python examples/custom_decoder.py
```

Replace `majority` with your decoder. Preserve the row order and return one frame for every shot, including failures to converge. For two observable bits, a returned row `[0, 1]` represents frame 2. The evaluator keeps the actual logical labels private. Use Python callbacks only with trusted code.

## 4. Reuse trials

```bash
python examples/reusable_panel.py
```

This creates a temporary panel, predicts with GF256 and compares two ways to use evidence. Intersection reuses marks only on identical wrong frames. Completion directly audits any other failures. The temporary folder is removed when the example exits. To keep a panel or work with a separate decoder author, use the [external workflow](PANELS.md).

These exercises are for learning. Choose your analysis before a research run and account for multiple comparisons. Use a fresh private seed for independent confirmation.
