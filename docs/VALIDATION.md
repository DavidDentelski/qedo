# Validation of the public GF integration

This version changes the prediction rule. Historical validation results belong to their original release. The [public GF reanalysis](../results/README.md) reports the complete replay. The preflight figures below refer to the smaller local diagnostic checks.

## Deterministic checks

- The installation test enumerates all eight effective paths in a repetition example. It checks both public configurations, the passive reference and fast engines, and widths 1 and 8192.
- The test suite checks small-model mass, logical labels, retained-path budgets, regional marks, little-endian bit order, zero fallback, source isolation, checkpoint resume and corruption detection.
- Study fixtures check trigger membership, reuse at identical wrong frames, strict reference loading, signed gains, exact limits and tail allocation.

## Archived preflight

Version 0.3.0a2 preserves the original gate arguments in all 47 circuits. The previous text conversion rounded probabilities in 11 Z-biased circuits. An idle basis now reports its initialization memory before its first prediction.

The full input check matched the recorded basis and logical truth on 6,438,000 draws across 31,840 batches. It compared 6,130,000 saved main syndromes and checked the fault paths, syndromes and uniforms on 106,298 saved traces. The secondary archive only has these detailed checks on traced rows. There were 145 batches with one idle basis.

The regression check covered all 12 reported input failures and two single-basis batches. Both public configurations decoded 3,260 draws. All 3,250 comparable archived frames and the corresponding batch nonconvergence counts agreed. This is a diagnostic sample.

The local preflight used the first and middle batches from each of 29 settings, totaling 11,440 saved shots. Both public constructors also accepted the zero syndrome for all 47 circuit–basis combinations. Of 10,860 predictions comparable with archived public configurations, none differed in frame or batch nonconvergence count. Only 60 sampled shots came from BB72.

The inventory found 31,840 checkpoints and 29,124,000 non-GF predictions. Unchanged binary donors explain 100,929 of the 103,553 previous main triggers. Reuse depends on full per-batch alignment. Secondary direct evidence must be rebuilt. These checks establish compatibility on the sampled inputs. No claim of full-run parity or certification follows from them.

## Performance

Local pilot extrapolations varied from 4.8 to 6.4 CPU-hours for GF-default and 8.1 to 11.2 for GF-all across the two builds. Allow 5–10 additional CPU-hours for missing or rebuilt audits. Local planning used 30–40 CPU-hours including a reserve for setup and variable search cost. These are estimates. Timing for the complete study belongs in the versioned report.
