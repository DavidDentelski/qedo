# Getting started with QEDO

This walkthrough takes about five minutes after installation. You will check an exact result, estimate remaining improvement from a sample and try a custom decoder. The example is a three-bit repetition circuit with an independent 8% bit-flip probability on each bit.

## Install and run the demo

Check the [Linux or WSL2 prerequisites](INSTALL.md) first. For a fresh installation, run these commands in a Linux terminal.

```bash
git clone https://github.com/DavidDentelski/qedo.git
cd qedo
bash install.sh
source "$HOME/.local/share/qedo/0.7.1/bin/activate"
qedo demo
```

Already installed? Open a terminal in the repository or extracted kit, then run only the last two commands. Use that terminal for the rest of the walkthrough.

## 1. Read the result

The demo enumerates eight possible error patterns. Majority decoding fails when at least two bits flip. Its exact logical error rate is `3 × 0.08² × 0.92 + 0.08³ = 1.8176%`. Each pattern is weighted by its probability. Four failing patterns out of eight do not give a 50% logical error rate.

The audit calls a failure **marked** when it contributes to a statistical lower bound on the best possible error rate. The fewer failures left unmarked, the tighter the direct bound can be. The [three-bit example in the proof](PROOF.md#why-even-the-best-decoder-can-fail) explains why some errors are inevitable.

The demo then gives a **separate example** of inference on independent trials. If an audit marks all 66 observed failures in a fixed sample, the one-sided 95% upper limit on relative improvement is about 4.44%. The enumeration itself is deterministic.

```bash
qedo run examples/repetition.stim --decoder gf --shots 10000 --seed 17
```

Here are the key lines from our test run.

```text
10,000 shots   174 block failures   LER 1.74000%
174 marked   0 unmarked   audit width 8,192
Upper bound on relative LER reduction   1.70695%   (95.000% one-sided confidence)
Lower bound on the best possible LER   1.53041%   (any decoder, 95.000% one-sided confidence)
```

The sample error rate varies around the exact 1.8176%. The 1.70695% figure bounds the fraction of the decoder's error rate that a better decoder could remove. With a finite sample, even zero unmarked failures leaves statistical uncertainty. Here the upper bound falls below the 5% target.

| Output | Interpretation |
|---|---|
| LER | Fraction of complete frames with any wrong logical bit |
| Marked | Failures counted by the audit's probability rule |
| Unmarked | Failures that still contribute to the observed upper estimate |
| Upper bound | Maximum relative reduction supported by the one-sided confidence procedure |
| Lower bound on the best possible LER | No decoder can go below this error rate on this circuit, at the stated confidence |
| Unresolved | Insufficient evidence to put the bound below the target |

A mark is part of an aggregate statistical argument. It cannot identify an individually uncorrectable shot. For a machine-readable result add `--json`.

## 2. Compare public decoder predictions

```bash
python examples/public_gf.py
```

This sends the four possible detector rows to two configurations of [Guided Frontier (GF)](GLOSSARY.md#decoding-and-auditing). GF-default uses the public defaults. GF-all targets all detectors on every circuit, turns off screening and uses a prediction search width of 256. Each should return frames `[0, 0, 1, 0]`. Use `--decoder gf256` on the run command to try GF-all. The audit width is independent of the prediction setting.

## 3. Try a custom decoder

```bash
python examples/custom_decoder.py
```

Replace `majority` with your decoder. Preserve the row order and return one frame for every shot, including failures to converge. For two observable bits, a returned row `[0, 1]` represents frame 2. The evaluator keeps the actual logical labels private. Use Python callbacks only with trusted code.

To see how much your decoder can improve at least, compare it with a second one on the same shots: `qa.audit(circuit, majority, second="gfr", shots=10_000)`, or `--second gfr` on the command line. Majority decoding is already optimal here, so the lower bound is 0. The [README](../README.md#audit-your-decoder) shows the three questions an audit can answer.

## 4. Reuse trials

```bash
python examples/reusable_panel.py
```

This creates a temporary panel, predicts with GF-all (`gf256`) and compares two ways to use evidence. Intersection reuses marks only on identical wrong frames. Completion directly audits any other failures. The temporary folder is removed when the example exits. To keep a panel or work with a separate decoder author, use the [external workflow](PANELS.md).

## 5. Check the benchmark results

```bash
python results/reproduce.py --check
```

This verifies the [160 reported comparisons](../results/README.md) from aggregate counts without running the simulations again. For independent confirmation choose the analysis in advance, account for multiple comparisons and use a fresh private seed.
