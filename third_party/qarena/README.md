# BB72 circuit credits

Copyright 2026 The QArena authors. The four BB72 Stim files in this study use the [Apache License 2.0](LICENSE). The original [NOTICE](NOTICE) is preserved here.

QArena implements the [Bravyi et al. memory schedule](https://arxiv.org/abs/2308.07915) for the [[72,12,6]] bivariate bicycle code. The source is [qarena-ai/decoder at f7836d2f](https://github.com/qarena-ai/decoder/tree/f7836d2f2f290bf2eb418fe94b95866bf6fe8315/circuits/bb72-bravyi-v1). The upstream [source inventory](https://github.com/qarena-ai/decoder/blob/f7836d2f2f290bf2eb418fe94b95866bf6fe8315/SOURCES.md) assigns Apache-2.0 to the BB circuits. The [manifest](https://github.com/qarena-ai/decoder/blob/f7836d2f2f290bf2eb418fe94b95866bf6fe8315/PUBLIC_MANIFEST.json) records the license and SHA-256 for each file.

| Original file in circuits/bb72-bravyi-v1 | SHA-256 before adaptation |
|---|---|
| X.stim | `e80ce35c0a36c3777094126f2c1b9452d83be0436d535139c80917e0b2d78b66` |
| Z.stim | `bbe76f61937014f5819a3de7a18d592f229f3aeaa6e91387c793331856092b3d` |

## Changes for QEC Audit

David Dentelski flattened and reserialized both circuits with Stim 1.16.0. The original noise rate was 0.003. The study uses two configurations for each basis.

| Study files | Noise |
|---|---|
| `bb_v_4_X.stim`, `bb_v_4_Z.stim` | Uniform circuit noise at 0.004 |
| `bb_z_5_X.stim`, `bb_z_5_Z.stim` | Z-biased circuit noise at 0.005, with reduced depolarization and an extra Z channel |

The code parameters, check schedule, 504 detectors and 12 logical observables are unchanged. All simulated trials and reported estimates were generated independently of QArena. The package contains no QArena detector batches, answer files or submissions.

In the source distribution, `study/plans/circuits.json` identifies the distributed files including attribution comments. The original exact inputs are identified by `study/plans/replay-circuits.json`. The precision tests verify that removing the new headers restores the exact study bytes.
