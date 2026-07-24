# Claims-to-evidence map

| Paper claim | Supporting artifact | Permitted wording |
|---|---|---|
| The data were audited and exact duplicates removed | `results/phase1/02_audit/dataset_audit.json` | 343,889 raw rows; one exact duplicate removed |
| Train/test evaluation is reproducible | `models/processed_arrays.npz`, `results/phase1/03_preprocessing/split_assignments.csv.gz`, `models/preprocessor.joblib` | frozen arrays, assignments, preprocessing, and models are archived |
| L32 strict lowers false positives | `tables/final/plaintext_operating_profiles.csv` | strict profile FPR 0.012620 on the frozen test split |
| L32 high-recall lowers missed attacks | same table | high-recall profile FNR 0.000520 on the frozen test split |
| The result was checked beyond one split | `tables/final/grouped_validation_summary.csv` | five grouped repeated holdouts with confidence intervals |
| Port reliance was tested | `tables/final/port_ablation_summary.csv` | source port, destination port, both ports, and ports+protocol were ablated |
| CKKS preserved accepted operating decisions | `tables/final/ckks_fidelity_summary.csv`, `ckks_profile_acceptance.csv` | no flips among 256 threshold-focused samples for accepted profiles |
| L32 strict requires 2^40 precision | same CKKS tables | L32 2^35 strict negative control had one decision flip and was rejected |
| Packing reduces communication | `tables/final/ckks_performance_summary_clean.csv` | bytes per flow fall with larger batches |
| Packing harms real-time behavior | Phase 2B performance table and `tables/final/adaptive_ablation_summary.csv` | measured latency/deadline penalties; do not call packing a throughput optimization |
| Adaptive policies were evaluated at scale | `results/phase2c_workload_replay/03_runs/run_metrics.csv` | six scenarios × five seeds × eleven policies = 330 completed replay runs |
| The system is SDN-oriented | architecture/methodology only | designed for SDN-enabled edge settings; evaluated by workload replay |
| Live OpenFlow/Mininet deployment | **No supporting artifact** | do not claim |
| Physical 6G deployment | **No supporting artifact** | do not claim |
| Statistically significant policy superiority | `paired_tests.json` does not support it | report means/CIs and trade-offs, not significance |
