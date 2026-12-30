# Evaluate a frozen external decoder

**You probably do not need this page.** If you can run the decoder yourself, use `qa.audit(circuit, decoder, shots=...)`, and add `second=` to compare two decoders. Panels are for scoring a decoder that someone else runs, without showing them the answers.

| Step | What it does |
|---|---|
| `build` | The same as `audit`, but also saves the shots in a folder, the panel |
| `predict` | Runs a decoder on the saved detector rows. It never sees the true answers |
| `evaluate` | Compares the predictions with the true answers and audits them |

A benchmark has a fixed circuit, shot count, reference decoder, sampling policy and audit configuration. Use a private POSIX location such as your WSL home folder. The example assumes a fresh directory. An optional private seed can be supplied for reproducibility.

## Evaluator

```bash
qedo build experiment.stim --decoder gf --shots 10000 --out panel
```

Only distribute the contents of `panel/public/`. That directory contains the circuit, an integrity manifest and consecutive zero-padded NumPy matrices. Keep `private/` under evaluator control, including the plan, seed, effective faults, true labels, uniforms, reference predictions and marks. File digests detect accidental changes. They do not authenticate a malicious sender.

## Decoder author

Freeze the algorithm and its fallback policy independently. Use only the public circuit and the syndrome of each shot. Output exactly one prediction per row. No truth, original errors, private model state or audit data are needed.

```python
import numpy as np
import qedo as qa

def decode(syndromes):
    return my_decoder.decode_batch(syndromes)

frames = qa.predict("public", decode)
np.save("candidate.npy", frames, allow_pickle=False)
```

A separate executable can read the sorted `*.npy` matrices directly and concatenate predictions in file and row order. For L observables, supply integers from 0 to 2^L − 1 or a binary array with L columns. An incorrect logical bit anywhere fails the block.

## Evaluator scoring

```bash
qedo evaluate panel --predictions candidate.npy --json
qedo evaluate panel --predictions candidate.npy --complete --json
```

The default intersection score counts reference marks only on shots where both decoders predicted the same wrong frame. That event is contained in the candidate failure event and in the donor marking event. Its probability is therefore bounded by the same optimal block error rate, even for multiple logical bits. This reuses the audit without new native searches. A decoder with different failures can receive a loose bound.

For public GF, add `--convergence flags.npy` to `predict` to save one boolean per shot. In Python, `qa.predict("public", "gf", details=True)` returns frames, convergence flags and decoder CPU seconds. Version 2 panels store the donor flags privately.

Both scores also compare the external decoder with the one given to `build`, on the same shots. If that one fails less often, `lower` says how much the external decoder can improve at least. See [the API](API.md#lower-bounds).

The complete score uses the original random number, samples and audit rule. It reuses stored decisions when the predicted frame agrees and directly recomputes every candidate failure with a different prediction. In a multi-bit model a change in the wrong frame can change the accounting. Neither method chooses the better mark per shot. The two scores have separate nominal coverage. Preselect a method or account for multiple comparisons before making a joint claim.

`qa.evaluate("panel", frames, complete=True)` is the equivalent Python call. A direct callback in the evaluator's process is for trusted code only. Use the separate public workflow for untrusted decoders. Supplying the row order is part of the contract. A raw prediction vector cannot establish correct ordering by itself.
