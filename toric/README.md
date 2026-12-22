# Blind audit of two decoders on the rotated toric code

**21 December 2026 · Exploratory study · p = 5% · Perfect syndrome**

The audit separated the two decoders correctly at both distances. It bounded the best possible relative improvement over joint refined GF below 1% in both cases. It established more than 5% improvement over UIUF at d = 6. The d = 4 UIUF bracket crosses the 5% decision threshold, despite its exact improvement being nearly 10%. That unresolved decision belongs in any report.

The loss is a block failure on either of two logical qubits. If R is a decoder's error probability and R* the minimum achievable using the same syndrome, headroom is H = 1 − R*/R. The percentage is relative to the decoder’s own LER.

| d | Decoder | Blind failures / 50,000 | Marked | Blind H | Follow-up block LER | Follow-up H |
|---|---|---:|---:|---:|---:|---:|
| 4 | UIUF | 2,210 | 1,986 | 2.155–11.845% | 4.598525% exact | 9.983504% exact |
| 4 | GF | 2,019 | 2,019 | 0–0.252% | 4.1394315% exact | 0.0000169% exact |
| 6 | UIUF | 905 | 539 | 31.523–44.612% | 1.76446% estimated | 40.589% [40.073–41.096%] |
| 6 | GF | 540 | 540 | 0–0.936% | 1.048293% estimated | 0.000406% [0–0.0474%] |

Blind limits are simultaneous at 95% for four decoder and distance pairs. The two d = 6 verification intervals have a separate simultaneous 95% guarantee. Displayed interval ends here are rounded outwards. See the JSON files for precision. The exact optimum is **4.139430791878%** at d = 4 and **1.048289059932%** at d = 6. GF differs from the optimum on 42 of 16,384 d = 4 syndromes. All GF failures receiving marks therefore does not imply exact optimality.

## Quick check

The four rows in results.csv use probabilities and fractions on a 0 to 1 scale. With NumPy and SciPy installed, run `python toric/inspect_results.py` from the repository root. It verifies the two locks, recomputes all four blind brackets from raw data, checks the d = 4 full table and recomputes the d = 6 verification intervals from the stored exact core contributions and conditional excesses.

## Public audit check

The blind run used the earlier research version of the audit. `public_audit.py` re-audits the stored predictions of both decoders with the installed public package at width 8,192, using both the fast and the reference engine. With QEDO installed, run `python toric/public_audit.py OUTPUT.json --workers 12` from the repository root. It checks both lock manifests against the hashes in METHODS.md before reading any draw.

[public_audit.json](public_audit.json) records the result for QEC Audit 0.3.0b1, the earlier name of QEDO. The public marks equal the original marks on every failure at both distances. The two engines agree, and all four blind brackets are unchanged. The run took about two seconds with 12 workers.

## Not included

The original replay used the earlier research source of QEDO, then called QEC Audit, with its study engine and a research patch of Guided Frontier. That source also holds unrelated private benchmark data, so it is not part of this repository. The scripts in experiment that import it (blind.py, audit_gf.py, exact4.py, split.py, checkoracle.py, symmetry_test.py and verify6.py) are kept unchanged as the code that produced the locked files. They do not run from this repository alone. replay_check.txt records the output of the original replay, and compare.py is its comparison step. Decoding and the exact evaluations therefore cannot be regenerated from here. The locks, all brackets, the d = 4 table, the d = 6 intervals and the public audit can.

## Reference timing

The original blind run used eight workers on one Linux x86-64 host. Paired decoding took 0.44 s and 1.41 s at d = 4 and 6. The subsequent audit of both decoders took 0.83 s and 0.93 s. This is a small, highly repetitive benchmark. Only 2,491 and 18,327 syndromes were distinct among the two sets of 50,000 draws, respectively. Repeated syndromes reused predictions. These timings exclude imports, compilation, model construction, saving, and ground-truth checks. They cannot be extrapolated to online decoding latency.

## Evidence

- The experiment directory holds the actual study. Its design.json predates any blind sampling. Each distance's SHA256SUMS locks the code, model, settings, sampled paths, predictions and bounds before the corresponding exact evaluation. Run sha256sum -c d4/SHA256SUMS and sha256sum -c d6/SHA256SUMS inside experiment. These are integrity checks, without a third-party time stamp.
- The draws.npz files contain effective fault vectors, face syndromes, true frames, independent uniforms, predictions, GF routes and marks. Prediction and mark columns are UIUF then GF. The decoders receive only the model and syndrome. The framework code came from the earlier research source of QEDO, whose historical studies are separate from this experiment.
- The d4 directory contains exact.json and all.npz. Its 16,384 by 16 probability numerators are decimal byte strings with common denominator 60^16. The two oracle.json files record integer optimal risks, including the d = 6 result with denominator 60^36.
- Verification at d = 6 uses the separate verification.json specification, check.json and independent.npz. The latter holds all evaluated syndrome IDs, predictions with route in the last column, the enumerated core, the fresh tail IDs and conditional excesses before excluding overlap.
- METHODS.md explains the bounds and the two exact algorithms. The repository's NOTICE and LICENSE preserve the source attribution and AGPL-3.0-only terms. The experiment code is under the same license.

This is a single code family, one noise rate and a specified unweighted UIUF implementation. These results do not establish calibration over repeated studies or performance with noisy measurements.
