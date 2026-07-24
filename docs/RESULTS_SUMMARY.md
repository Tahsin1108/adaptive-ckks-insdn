# Canonical results summary

## Plaintext test operating profiles

| Profile | Accuracy | Macro-F1 | Attack recall | FPR | FNR |
|---|---:|---:|---:|---:|---:|
| L24 balanced (2% policy) | 0.994847 | 0.991661 | 0.998960 | 0.022386 | 0.001040 |
| L32 strict (1% policy) | 0.992720 | 0.988355 | 0.993994 | 0.012620 | 0.006006 |
| L32 high recall (2% policy) | 0.994847 | 0.991647 | 0.999480 | 0.024564 | 0.000520 |

These metrics come from `results/phase1/04_linear/linear_24_vs_32_same_fpr.csv`.

## Grouped repeated validation

Across five grouped holdout seeds, L32 had mean macro-F1 0.990362 under its maximum-macro-F1 policy, 0.961361 under the strict 1% policy, and 0.982601 under the 2% policy. L24 had corresponding means of 0.989791, 0.903100, and 0.975011. Confidence intervals and all metrics are in `tables/final/grouped_validation_summary.csv`.

## Final CKKS fidelity

- L24 / `lin8192_s35_compact`: 100% agreement for the accepted balanced policy; logit MAE approximately 1.87e-4.
- L32 / `lin8192_s40_compact`: 100% agreement for strict and high-recall policies; logit MAE approximately 3.36e-6.
- L32 / `lin8192_s35_compact`: accepted for high recall but rejected for strict operation because one decision changed among 256 threshold-focused samples.

See `tables/final/ckks_fidelity_summary.csv` and `ckks_profile_acceptance.csv`.

## Adaptive workload replay

The full replay contains 330 completed policy runs. Overall adaptive-ablation means were:

| Policy | Macro-F1 | FPR | FNR | P95 latency (s) | Deadline violation | Bytes/flow | Switches/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive fixed threshold | 0.954524 | 0.015884 | 0.002995 | 5.802568 | 0.204310 | 359560.0 | 1.007 |
| Adaptive full dual context | 0.945910 | 0.020622 | 0.002506 | 5.745194 | 0.207472 | 348009.4 | 2.182 |
| Adaptive no packing | 0.945894 | 0.020707 | 0.002334 | 1.855447 | 0.135379 | 352128.9 | 1.600 |

Packing reduced communication per flow but was not a throughput optimization and caused major real-time latency/deadline penalties. The real-time recommendation therefore keeps direct inference as the default.

The generated Phase 2C recommendation selected `ADAPTIVE_FULL_DUAL_CONTEXT` only from a restricted pair of candidates. The paper must show the full ablation and avoid claiming that it is universally best.
