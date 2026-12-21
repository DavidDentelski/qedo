# Long campaign commitment · 21 December 2026

This commitment precedes the first pilot draws. The SHA-256 digest of the exact bytes of `public-plan.json` is

```text
727612ebab39957afaf9d13cefcf3357ef13bebaf38158866968385831d5e20b
```

The plan commits to the circuits, model and software identities, shot ranges, analysis and the SHA-256 digest of the private random seed. The seed is a 64-character lowercase hexadecimal string hashed as ASCII without a trailing newline. The original plan bytes and seed can be checked against these commitments after the study.

The fixed grid covers 60 settings and 870,000 shots across HGP34, HGP65, BB72, BB90, transversal CNOT, merge and split, and lattice surgery CNOT. Gross is excluded. The pilot contains the first 1% of each setting (8,700 shots total). It is for timing, memory and storage estimates only. A subsequent run under this plan retains that exact prefix. Any change to the scientific design requires a new commitment and new seeds.

The study evaluates unmodified Guided Frontier v1.0.0 with its defaults and the public GF256 configuration. It includes BP+OSD-0 on 28 memory settings and PyMatching on 24 compatible operation settings. The target is a possible relative reduction in block error rate strictly below 5%. The simultaneous analysis allocates 0.05 across two endpoints for each of 172 rows.
