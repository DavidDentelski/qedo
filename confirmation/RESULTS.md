# Fresh confirmation on 18 settings

Both public Guided Frontier configurations and the comparison decoders used the same 6,130,000 new trials. The nine surface-code settings have circuit distance 5. The nine XYZ color-code settings have circuit distance 3. Both have nominal distance 5.

## How often was the possible relative improvement below 5%?

The primary analysis allocates a total error budget of 5% across two improvement endpoints for each of 108 rows. The separate binomial calculation is a diagnostic on the same failures and marks. The last column repeats the paired calculation with the archived study’s stricter endpoint budget.

| Decoder | Median paired upper | Median separate upper | Paired below 5% | Separate below 5% | Paired below 5% at archived allocation |
|---|---:|---:|---:|---:|---:|
| GF-default | 1.82% | 13.84% | 12/18 | 0/18 | 12/18 |
| GF256 | 1.66% | 13.96% | 18/18 | 0/18 | 18/18 |

## All public GF settings

LER is the observed block error rate. Upper is the upper confidence limit on its possible relative reduction under the fixed model. A wide limit leaves room for uncertainty.

| Code | Noise | Physical rate | Shots | Default LER | Default upper | GF256 LER | GF256 upper |
|---|---|---:|---:|---:|---:|---:|---:|
| XYZ color | unequal | 0.3% | 270,000 | 0.977% | 1.39% | 0.973% | 1.65% |
| XYZ color | unequal | 0.5% | 80,000 | 3.542% | 1.04% | 3.534% | 1.49% |
| XYZ color | unequal | 0.7% | 40,000 | 7.580% | 1.87% | 7.562% | 2.42% |
| XYZ color | uniform | 0.3% | 290,000 | 0.914% | 1.38% | 0.906% | 1.06% |
| XYZ color | uniform | 0.5% | 80,000 | 3.281% | 1.39% | 3.279% | 1.66% |
| XYZ color | uniform | 0.7% | 40,000 | 6.938% | 2.09% | 6.980% | 2.98% |
| XYZ color | Z-biased | 0.3% | 280,000 | 0.918% | 0.65% | 0.919% | 0.91% |
| XYZ color | Z-biased | 0.5% | 90,000 | 3.089% | 0.53% | 3.081% | 0.47% |
| XYZ color | Z-biased | 0.7% | 40,000 | 6.800% | 0.61% | 6.817% | 0.74% |
| Surface | unequal | 0.3% | 1,230,000 | 0.232% | 12.72% | 0.208% | 2.06% |
| Surface | unequal | 0.5% | 280,000 | 1.003% | 9.72% | 0.941% | 2.30% |
| Surface | unequal | 0.7% | 110,000 | 2.747% | 9.91% | 2.588% | 2.22% |
| Surface | uniform | 0.3% | 1,550,000 | 0.204% | 13.85% | 0.180% | 2.08% |
| Surface | uniform | 0.5% | 320,000 | 0.922% | 10.19% | 0.842% | 2.58% |
| Surface | uniform | 0.7% | 130,000 | 2.401% | 9.28% | 2.255% | 2.50% |
| Surface | Z-biased | 0.3% | 950,000 | 0.264% | 2.10% | 0.261% | 1.24% |
| Surface | Z-biased | 0.5% | 250,000 | 1.138% | 1.76% | 1.114% | 0.95% |
| Surface | Z-biased | 0.7% | 100,000 | 2.751% | 1.38% | 2.707% | 1.14% |

## Checks and limitations

- GF-default had 50,647 failures, 1,825 unmarked failures and 0 nonconverged predictions.
- GF256 had 49,013 failures, 447 unmarked failures and 0 nonconverged predictions.

The result concerns these circuits, noise models and decoder inputs. The sample uses independent seeds on the original main grid. Larger distances and BB72 are outside this confirmation.

[All 108 rows](intervals.csv) · [Protocol and verification](README.md) · [Shot-level outputs](raw/)
