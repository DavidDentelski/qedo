# API and statistical contract

## Fixed decoder

```python
import qedo as qa

auditor = qa.Auditor("memory.stim", audit_width=8192, engine="fast")
result = auditor.evaluate("gf", shots=10000, batch_size=1024, workers=1,
                          confidence=0.95, threshold=0.05)
print(result.summary())
values = result.to_dict()
```

A circuit may be a `stim.Circuit` or a filesystem path. The convenience function `qa.audit(circuit, decoder="gf", shots=...)` forwards evaluator options. `qa.upper_bound(failures, marked, confidence=0.95)` calculates the conditional upper limit separately. A zero-failure run returns the conservative value 1 and the decision `no_failures`.

The supported experiment uses the undecomposed effective detector error model. Repeated identical logical and detector signatures are combined by parity. Compiled probabilities must lie in (0, 0.5], with no unaccounted offsets. A fault with probability exactly 0.5, such as `X_ERROR(0.5)` or two identical faults combined by parity, is accepted. A circuit must have detectors, nontrivial modeled noise, deterministic logical information in the absence of noise, and 1–12 observable bits. Limitations of the native frontier representation also apply. A model conversion failure is an error.

### Options

- `decoder` can be a [built-in name](#built-in-decoders) or a trusted Python callable receiving only a copy of the uint8 detector matrix. It returns a 1D integer vector, or a 2D integer or boolean matrix with one bit per observable. Specify a deterministic fallback for every shot. No abstentions or postselection. Both public GF options retain nonconverged shots with a zero frame. The result records their count.
- `shots` must be a fixed positive integer selected before evaluation. A seed and batch size define stable, separately spawned fault and count streams. Worker count is independent of these streams. A seed omitted on a new run is generated privately. For a reproducible standalone run provide a seed and retain it privately, or use a checkpoint.
- `audit_width` from 1 to 131072 sets the primary and representative searches. This experimental knob never changes decoder predictions. The primary window is 16, guide beta 0.40 and regional widths 16384, 32768 and 16384. Regions stop once a mark is certain. No monotone improvement guarantee applies. Large widths may exhaust memory.
- `engine="reference"` disables the accelerated audit paths and uses full mass buffers and the original allocation routine. Both modes share a compiled implementation. Use it for regression testing.
- `checkpoint` stores private, integrity-checked counts per completed batch. Resume with the same parameters, source and dependencies. The worker count may change. A custom decoder requires an immutable `decoder_id` identifying code, weights and fallback policy. The caller is responsible for updating that identity. A POSIX owner-only folder is required. Incompatible or damaged records produce errors.
- `workers` defaults to one. With multiple workers use an importable top-level callable and protect the driver with `if __name__ == "__main__":`. Set BLAS thread counts to one before Python starts. Each worker holds its own evaluator model. With `gf` or `gf256`, one isolated GF process builds the public decoder once and forks one copy per worker, which share its memory; failures are then audited one per job. Pass `share_decoder=False` (command line: `--no-share-decoder`) to give each worker its own GF process instead. Draws, predictions, marks and counts are identical either way. On Linux, set `QEDO_SHARE_AUDIT=1` before Python starts to fork the audit workers from one evaluator model instead of building one per worker; this cuts audit memory by roughly 70% with four workers and more with more. It applies to the shared-decoder path and to `audit_failures`, and only to a single-threaded driver without the exclusive model; otherwise QEDO uses the default separate builds. Marks are identical either way. Size memory on a pilot before scaling.
- `records` accepts a private frozen NPZ for evaluation without sampling. Omit the seed. Input records are loaded once per process, so plan memory accordingly.

## Built-in decoders

Pass a name as `decoder` to `qa.audit`, `Auditor.evaluate`, `qa.build`, `qa.predict` or the command line. Each decoder is loaded the first time it is named; importing QEDO loads none of the optional packages. Every decoder receives only the detector rows. A checkpoint records the name, the outside package version and any decoder arguments.

| Name | Settings | Package |
|---|---|---|
| `gf`, `gf256` | Unmodified Guided Frontier v1.0.0 in an isolated process | included |
| `gfr` | GF 1.1.2 with BP screen and X/Z conditioning. A shot that does not converge or decides at a Frontier rung with a top-two gap below 8 nats is rechecked on the joint model: sweeps of width 256, 1,024 and 2,048, an optional split on one uncertain fault, summed class masses and a final width-4,096 sweep | included |
| `pymatching` | `Matching.from_detector_error_model` on the decomposed model | `pymatching` |
| `cm` | As `pymatching`, with `enable_correlations=True` | `pymatching` 2.3 or later |
| `bposd` | `ldpc.BpOsdDecoder`: 30 iterations, minimum-sum with scaling 0.8, parallel schedule, OSD-CS order 4 | `ldpc` 2.4 |
| `relay-bp` | `relay_bp.RelayDecoderF32`: gamma0 0.2, 500 first-set iterations, 50 sets of 50, gamma range (-0.24, 0.66), stop after 10 converged, seed 913046 | `relay-bp` 0.3 |
| `tesseract` | `TesseractConfig`: beam 3, queue limit 200,000, seed 17 | `tesseract-decoder` |

`bposd` and `relay-bp` use the merged detector error model in Stim's order. Without arguments the outside decoders use the settings of the QEDO paper, listed above. `gfr` searches the joint model that the audit already builds and returns a zero frame where GF would abstain. It needs about twice the peak memory of `gf256` per worker, about 1.5 GiB on the Gross code. `qa.decoder(name, circuit)` returns any of the new names as a function of the detector rows.

```python
import qedo as qa

predict = qa.decoder("relay-bp", "memory.stim")
frames = predict(detector_rows)        # one integer frame per row
```

### Your own decoder settings

For `bposd`, `relay-bp` and `tesseract`, `decoder_args` passes keyword arguments to the package's constructor (`ldpc.BpOsdDecoder`, `relay_bp.RelayDecoderF32`, `tesseract.TesseractConfig`). With arguments, QEDO passes only those, so the package's own defaults apply to every argument you leave out; the paper's settings are not mixed in. QEDO supplies only the check matrix and error probabilities (`bposd`, `relay-bp`) or the detector error model (`tesseract`). An argument name the package does not know raises the package's own error.

```python
qa.audit("memory.stim", decoder="relay-bp", shots=10_000, seed=17,
         decoder_args={"gamma0": 0.1, "pre_iter": 80, "num_sets": 100, "stop_nconv": 5})
qa.decoder("bposd", "memory.stim", max_iter=100, osd_method="osd_cs", osd_order=10)
```

- The same keyword works in `Auditor.evaluate`, `qa.build` and `qa.predict`. On the command line repeat `--decoder-arg KEY=VALUE` with `run`, `build`, `predict` and `evaluate --decoder`. A value is read as JSON (`10`, `0.5`, `true`, `null`, `[-0.2, 0.6]`) and otherwise as text.
- Values must be numbers, strings, booleans, `None` or lists of them. Lists reach the package as tuples, for example `gamma_dist_interval`.
- The result and its JSON output show the arguments. A checkpoint stores them, so a run with other arguments, or with none, needs a new directory. Runs without arguments keep their previous checkpoints.
- `gf`, `gf256`, `gfr`, `pymatching` and `cm` take no arguments. For other settings of those, or another decoder, pass your own function as `decoder`.

## Mutually exclusive outcomes

```python
result = qa.audit("memory.stim", decoder, shots=10000, exclusive=True)
```

By default QEDO audits Stim's detector error model, where every fault is independent. With `exclusive=True` (command line: `--exclusive`) each location where at most one outcome can occur becomes one group:

- each target of `PAULI_CHANNEL_1` and `DEPOLARIZE1`, and each target pair of `PAULI_CHANNEL_2` and `DEPOLARIZE2`;
- each `E` instruction together with the `ELSE_CORRELATED_ERROR` instructions that follow it. A branch has probability p times the probability that every earlier branch was skipped.

Groups are independent of each other. All other noise, such as `X_ERROR` or noisy measurements, must convert with Stim's strict detector error model; each of its faults becomes its own group. Heralded channels are refused. Stim finds each outcome's detector and logical effect itself, from a copy of the circuit that gives every outcome its own marker. Within a group, outcomes with the same effect are combined and outcomes without effect count as no event. At most 255 outcomes with distinct effects per group. Probabilities are read from their shortest decimal text.

Use it for noise that Stim's detector error model cannot represent exactly, such as `PAULI_CHANNEL_2` or `ELSE_CORRELATED_ERROR`. Stim already converts `DEPOLARIZE1`, `DEPOLARIZE2` and `PAULI_CHANNEL_1` exactly, so both modes have the same optimal error rate there; only the search differs.

QEDO samples shots from the groups itself. The audit is the same as in the binary model, except that the search chooses one outcome per group, and a regional search takes whole groups (see [the proof](PROOF.md#mutually-exclusive-outcomes)). Built-in decoders still read the original circuit: public GF and PyMatching need a circuit Stim can convert, and PyMatching uses Stim's approximate conversion for exclusive outcomes. Otherwise pass your own decoder.

Error columns follow the exclusive model: Stim's strict faults in their order, then each group's outcomes in circuit order (`Auditor(..., exclusive=True).model.groups` lists them). Replay, frozen records and `audit_failures` use these columns; `audit_failures` then takes no `dem`. A path that uses two outcomes of one group is refused. Checkpoints and panels record the mode, and a run cannot resume in the other mode. Results carry `exclusive=True`.

## Results

`ler` means observed logical block error rate. `upper` bounds the relative improvement available at the same observation and noise model. `threshold` is a fraction. A verdict of `below_threshold` uses a strict comparison at full precision. `unresolved` does not imply a better decoder exists. `primary_marked`, `regional_attempts` and `marked` separate the two computational stages. CPU times cover decoder and audit operations, excluding initial model construction. On resume the totals include completed batches and elapsed time covers this invocation. A supplied prediction file incurs no measured decoder time.

The JSON includes `unmarked_share` and `sampling_margin`. The latter is the upper limit minus the observed unmarked fraction. The observed share includes true headroom, possible audit slack and sampling fluctuation. It cannot identify intrinsic slack by itself. No-failure runs report null in both fields. A fixed confidence applies to a single planned result. Allocate error probability before making multiple simultaneous claims.

## Lower bounds

```python
r = qa.audit("memory.stim", my_decoder, second="gfr", shots=100_000, seed=17)
print(r.lower, r.upper, r.optimal_lower)
```

| Value | Meaning |
|---|---|
| `r.optimal_lower`, `qa.lower_bound(shots, marked, confidence=0.95)` | Lower limit on R*, the best possible logical error rate. P(marked) ≤ R* whichever decoder is audited, so the limit holds for every decoder with the same circuit, noise and information |
| `r.lower`, `qa.improvement_floor(failures, corrected, new, confidence=0.95)` | Lower limit on the relative LER reduction available to the audited decoder, because the second decoder fails less often on the same shots |

**Best possible LER.** `optimal_lower` is a one-sided Clopper-Pearson limit on the mark rate, and 0 without marks. It needs a shot count fixed in advance. If you sampled until a number of failures was reached, as `failures=` allows, it is only approximate. Without a decoder, `qa.audit(circuit, shots=...)` audits `gf`.

**Second decoder.**

- `second` is a built-in name or a function, like `decoder`. It gets the same detector rows, and only its failures are counted. The marks, `upper` and `optimal_lower` do not change. For your own settings of a built-in decoder pass `second=qa.decoder("bposd", circuit, max_iter=100)`.
- `corrected` counts the audited decoder's failures that the second one gets right, and `new_failures` the shots where only the second one fails. The error ratio is P(second fails | first fails) + P(only second fails) / P(first fails). Each term gets an exact limit at half the error probability. This is the method behind the floors in the paper.
- `lower` is 0 when the second decoder is not clearly better, `None` when the audited decoder never failed or no second decoder was given. To learn how much the second one can improve, swap the two.
- `upper` and `lower` are two separate one-sided limits. For a joint statement at 95%, run with `confidence=0.975`. Choose the second decoder before looking at the shots.
- With several workers, each worker builds its own copy of both decoders. With a checkpoint, `second` must be a built-in name. The reported decoder CPU time does not include the second decoder.
- If the second decoder runs elsewhere, use a [panel](PANELS.md).

The JSON output has `optimal_lower` for every result. With a second decoder it also has `second`, `second_failures`, `corrected`, `new_failures` and `lower`.

## Failures from your own decoding

Sample and decode outside QEDO, then give it only the failed shots. Sample with Stim and keep the fired faults:

```python
dem = circuit.detector_error_model()
det, obs, err = dem.compile_sampler().sample(shots, return_errors=True)
pred = my_decoder(det)                       # (shots, observables), 0/1
fail = np.any(pred != obs, axis=1)
np.savez("failures.npz", shots=shots, syndromes=det[fail], errors=err[fail],
         truth=obs[fail], predictions=pred[fail])

result = qa.audit(circuit, failures="failures.npz")
```

`failures` is an NPZ path or a mapping of arrays. `qa.audit` takes either a decoder or failures, not both. The same call is `Auditor.audit_failures(failures, ...)`.

| Key | Type and meaning |
|---|---|
| shots | Total number of shots sampled, including those that succeeded |
| syndromes | F × D binary detector outcomes of the failed shots |
| errors | F × E binary fired faults, one column per error of the Stim model in flattened order, as `return_errors=True` gives them |
| truth | F integer logical frames or F × L binary observable rows |
| predictions | The decoder's guesses, in the same form |

Options: `dem` names the Stim model you sampled from, as a `stim.DetectorErrorModel` or a path, if it is not `circuit.detector_error_model()`. A decomposed model is accepted. Its faults and probabilities must match the circuit's model. `seed` makes the marking uniforms reproducible; QEDO always draws them itself. `workers`, `confidence`, `threshold` and `label` work as in `evaluate`; `audit_width` and `engine` as for the auditor.

QEDO maps faults with the same detector and logical effect to one effective fault. The parity of their draws has that fault's probability, so the mapping is exact. It refuses a row whose prediction equals its truth, a row whose faults do not reproduce its syndrome and truth, a fired fault with probability zero, and a model that differs from the circuit's. It cannot check that the shots were drawn independently from that model, or that every failure was included. The bound holds only if they were. The shot count enters only the logical error rate; the bound on headroom uses the failures alone.

## Noise that changes from shot to shot

Some noise is simulated in two steps: draw a configuration, such as which qubits are found lost at readout, then sample shots from that configuration's circuit. Each configuration has its own circuit and its own optimal error rate. Which circuit to audit depends on what the decoder knows.

**The decoder is told the configuration**, for example because lost qubits are detected at readout. Audit each configuration's circuit with its own decoder and add the counts. QEDO samples the shots, so it knows the fault behind every failure. You give only the circuit and the decoder of each configuration:

```python
import qedo as qa

shots = failures = marked = 0
for i, config in enumerate(configs):          # drawn as in your simulation
    circuit = build_circuit(config)           # this configuration's circuit
    decoder = build_decoder(config)           # your decoder, told the configuration
    r = qa.audit(circuit, decoder, shots=n, seed=seed + i, exclusive=True)
    shots += r.shots
    failures += r.failures
    marked += r.marked
ler = failures / shots
upper = qa.upper_bound(failures, marked)      # headroom bound for the averaged error rate
```

- Draw the configurations independently from their distribution and give each the same number of shots, fixed in advance. A configuration drawn k times can run once with k × n shots. Configurations without failures still count in `shots`.
- What a configuration leaves hidden, such as when a lost qubit was lost, goes into its circuit as noise. Effects that occur only together form an `E` / `ELSE_CORRELATED_ERROR` chain, and `exclusive=True` audits such chains exactly. Without chains the option is not needed.
- In each configuration, marked failures are no more frequent than optimal failures. The pooled unmarked share therefore bounds the headroom against the optimal decoder that is told the configuration, as yours is, and `marked / shots` estimates a lower bound on the averaged optimal error rate.
- Do not audit one averaged circuit in this case. Its optimal decoder is not told the configuration, so its error rate can exceed what your decoder could reach, and the bound may not hold.
- Cost: one model build per distinct configuration. Sampling and decoding scale with the total number of shots, and the search with the number of failures. Several workers follow the rule under Options.

**The decoder is not told the configuration.** Its optimum then sees only the syndrome, and the right model is the average over configurations. Write it as one circuit in which every possible loss is a noise channel with its probability, and audit that circuit as usual. A loss at one moment that leaves the qubit fully mixed is `DEPOLARIZE1(0.75*q)`, with `q` the loss probability. A loss whose effects occur only together, such as an atom that stays lost, is an `E` / `ELSE_CORRELATED_ERROR` chain audited with `exclusive=True`. A group can have at most 255 outcomes.

## Frozen record format

An evaluator can call `auditor.replay(errors=E, syndromes=S, truth=Y, uniforms=U, predictions=G)` to score previously frozen predictions without invoking a decoder. The CLI `run --records` and `build --records` instead compute predictions using a supplied decoder. Supply the following NPZ fields.

| Key | Type and meaning |
|---|---|
| circuit_sha256 | Scalar string with `auditor.digest` |
| errors | N × M binary effective paths in the compiled model's column order |
| syndromes | N × D binary detector events in Stim order |
| truth | N integer logical frames or N × L binary observable rows |
| uniforms | N floating-point independent counting uniforms in [0, 1) |

Path projection, label ranges and circuit identities are checked. These checks cannot verify random sampling, independence or blindness. Preserve the exact model, probabilities and original sampling protocol. Never use untrusted callbacks in the evaluator process or distribute the record file.

## Public Guided Frontier

The isolated subprocess loads the pinned distribution with Python isolated mode. The worker checks the installed Python sources, the imported native module against its wheel record and both module locations. It sends decoder and dependency versions, import path, parameters and native digest back to the evaluator. Use a trusted wheel built from the pinned checkout. Set `QEDO_GF_PYTHON` to an absolute Python path to use a separate virtual environment. The default uses the current interpreter in a separate process.

```python
import stim
import numpy as np
from qedo import PublicGF

c = stim.Circuit.from_file("examples/repetition.stim")
rows = np.zeros((1, c.num_detectors), dtype=np.uint8)
with PublicGF(c, ("gf", "gf256"), basis="Z") as model:
    print(model.info)
    for method, (frames, converged, seconds) in model.predict(rows).items():
        print(method, frames, converged, seconds)
```

Each row goes to `decode_shot(row, return_risk=True)` once per requested configuration, including repeated syndromes. GF-default calls `FrontierDecoder.from_circuit(c)`. GF-all (`gf256`) calls `from_dem(c.detector_error_model(), is_target_det=np.ones(c.num_detectors, dtype=bool), m_screen=None, K=256, deltas=(10., 15.))`. CPU timing covers the decoder loop in the child. The output uses unsigned little-endian 16-bit frames in shot order. A set bit at position zero means logical observable zero is flipped.

## Saved references

Point `QEDO_REFERENCES` at a completed [reanalysis report](REANALYSIS.md). Use `cases()`, `circuit(key, basis)` and `inputs(key)` before prediction. Basis 0 means X and 1 means Z. Only the evaluator should construct `Scorer(key)`. Its `score(predictions)` applies a fixed donor pool on main settings and the paired comparison with GF-default marks on secondary settings. Use `reference("GF-default")` or `reference("GF256")` for the two archived public arms. `GF256` is the data label for GF-all. `from_counts` uses separate exact limits with a split tail. Legacy files, unverified smoke reports and incompatible panels are rejected.

For one planned bracket `alpha` is split between its two endpoints. To reproduce the 160-row family allocation pass `alpha=0.05/160`. Preserve signed gains and inspect unexpected intervals. `upper_one_sided` is a separate single-endpoint calculation.
