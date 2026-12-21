# QEC Audit glossary

## Reading an audit

| Term | Meaning |
|---|---|
| Shot | One simulated trial of the circuit. |
| Syndrome | The detector readings available to the decoder. Different fault histories can give the same readings. |
| Logical frame | The complete set of logical bits the decoder predicts. A block fails if any bit is wrong. |
| Logical error rate (LER) | The probability of a block failure. The observed LER is the number of failures divided by the number of shots. |
| Relative improvement | The fraction of the current LER a better decoder could remove using the same information. Going from 1% to 0.95% LER is a 5% relative improvement. |
| Marked failure | A failure counted by the audit's probability rule. The total probability of a mark is at most the optimal LER. A mark cannot tell us whether that particular error was unavoidable. |
| Unmarked failure | A failure outside the count. In a direct audit, an upper confidence limit on the unmarked fraction of failures bounds possible relative improvement. |
| Unresolved | The evidence leaves open whether the possible improvement crosses the target. A wide interval can result from observing too few failures. |

## Decoding and auditing

- **Guided Frontier (GF)** searches over fault explanations for the syndrome. Both study configurations use the unmodified public decoder, version 1.0.0.
- **GF-default** (`--decoder gf`) uses `FrontierDecoder.from_circuit(circuit)` with the upstream defaults.
- **GF-all** (`--decoder gf256`) uses `from_dem` with all detectors targeted, `m_screen=None`, `K=256` and `deltas=(10.0, 15.0)`. On CSS circuits such as the surface code, GF-default splits the detectors into a target sector and a complementary sector. On non-CSS circuits such as the XYZ color code it already targets all detectors. GF-all targets all detectors on every circuit. It also turns off screening and uses a search width of 256 instead of 8,192. Code, data files, generated tables and the committed study plans call it `GF256` or `gf256`. The [example](../examples/public_gf.py) runs both configurations.
- **Detector error model (DEM)** lists possible fault mechanisms, their probabilities and the detector and logical bits they flip. A **fault path** records which effective faults occurred in one simulated shot.
- **Audit width** limits how many search states the evaluator retains. The main audit uses a width of 8,192 for both GF configurations. Changing prediction width and changing audit width affect different computations.
- **Belief propagation (BP)** passes messages between fault and detector variables to estimate likely faults. In the audit these estimates guide which paths to keep. **BP+OSD** also uses ordered statistics decoding to find a correction.
- **MWPM** stands for minimum-weight perfect matching. The surface-code results also include **Correlated MWPM**, labeled `Correlated` in the archived CSV, which accounts for correlations between detection events.
- **Tesseract** searches for a likely combination of faults that explains the observed syndrome. See the [Tesseract paper](https://arxiv.org/abs/2503.10988).
- **Chromobius** decodes color codes by mapping their detection events to a matching problem. The [secondary study](../study/plans/breadth.csv) uses it on the Superdense circuits. See the [Chromobius paper](https://arxiv.org/abs/2312.08813).
- **LSD** stands for [localized statistics decoding](https://arxiv.org/abs/2406.18655). It uses BP estimates to grow and solve local clusters of faults. `LSD0` and `OSD0` denote the order-zero versions of LSD and ordered statistics decoding, respectively.
- **Relay** refers to [Relay-BP](https://arxiv.org/abs/2506.01779), which passes information between successive runs of belief propagation. `Relay5` and `Relay50` allow up to 5 and 50 relay sets, respectively. The study also uses different iteration and stopping limits for these configurations.

## Sharing evidence

**Paired bound.** The main study keeps track of which failures were marked on the same shots. If 98 of 100 failures are marked, the observed unmarked fraction is 2%. The upper confidence limit also accounts for sampling uncertainty. **Separate binomial bounds** instead estimate the failure and mark rates individually before combining them.

A **donor** is a decoder whose failures can trigger an audit. A **trigger** selects a shot for evaluation. The marking rule then decides whether the shot contributes to the count. A **held-out decoder** has no say in selecting those shots.

For example, if GF-default fails a one-bit shot, it triggers an audit in the main study. If the audit marks that failure and GF-all also fails, GF-all can use the mark. If only GF-all fails, it cannot trigger an audit for itself. For multiple logical bits, reuse requires the same shot **and the same wrong frame**. See the [reanalysis rules](REANALYSIS.md#evidence-and-interpretation).

## Codes and noise

- **Nominal distance** describes the code. **Circuit distance** counts the fewest circuit faults that can change the logical answer without firing a detector. The [main settings](../study/plans/main.csv) use nominal distance 5. Circuit distance is 5 for the surface code and 3 for the XYZ color code.
- **XYZ color code** refers to the color-code circuit that cycles through the X, Y and Z Pauli axes during repeated checks. Its gates and detectors are those of Stim's built-in `color_code:memory_xyz` generator at distance 5 with 5 rounds. The uniform-noise circuits are identical to the generator's output. The unequal and Z-biased circuits change only the noise. One auxiliary qubit measures each face, and Stim's error search finds an undetected logical error made of only 3 faults.
- **Superdense** is a [color-code circuit](https://arxiv.org/abs/2312.08813) that uses pairs of entangled auxiliary qubits to measure X and Z checks. In `Superdense d7`, the 7 is the nominal code distance.
- **HGP34 and HGP65** are [hypergraph product codes](https://arxiv.org/abs/0903.0566) constructed from classical parity checks. The numbers count data qubits. Both belong to the family of quantum low-density parity-check (qLDPC) codes.
- **BB72** is the 72-data-qubit [bivariate bicycle code](https://arxiv.org/abs/2308.07915) in the secondary study. Each shot tests a frame of 12 logical bits.
- **Uniform noise** uses the same nominal probability `p` for the modeled error channels. **Unequal noise** varies the probability by operation. For example, at `p = 0.3%` the [XYZ circuit](../study/circuits/c5_u_3_Z.stim) uses 0.15% after reset and 0.6% before measurement.
- **Z-biased noise** favors phase flips. The [corresponding XYZ circuit](../study/circuits/c5_z_3_Z.stim) combines reduced depolarizing noise with additional Z errors.

[First audit](QUICKSTART.md) · [Mathematical argument](PROOF.md) · [Benchmark results](../results/README.md)
