# Threat- and Load-Adaptive CKKS Inference for Privacy-Preserving Intrusion Detection in SDN-Enabled 6G Edge Networks

This repository contains the code and evidence package for a **workload-replay evaluation** of privacy-preserving intrusion detection using CKKS encrypted inference on the InSDN dataset.

## Scope

The completed study includes leakage-aware preprocessing, grouped train/validation/test evaluation, port ablations, CKKS context screening, targeted encrypted-fidelity and performance confirmation, and adaptive workload replay. It **does not** claim a live Mininet/Ryu/OpenFlow deployment or testing on a physical 6G network.

## Canonical experiment stages

1. `pipelines/phase1_colab/`: audit, grouped preprocessing, L24/L32 training, neural ablations, and export.
2. `pipelines/phase2a_colab/`: five grouped repeated holdouts, port ablation, and feature stability.
3. `scripts/phase2b_context_screen_colab.py`: broad CKKS context and square-model feasibility screen.
4. `scripts/phase2b_targeted_colab.py`: final 256-sample fidelity confirmation and 15-repeat performance/memory benchmark.
5. `scripts/phase2c_workload_replay_colab.py`: six scenarios, five seeds, eleven policies, and 330 paired workload-replay runs.

## Final operating profiles

| Profile | Features | CKKS context | Threshold policy | Intended role |
|---|---:|---|---|---|
| L32 strict | 32 | `lin8192_s40_compact` | 1% validation-FPR | default low-false-positive operation |
| L32 high recall | 32 | `lin8192_s40_compact` | 2% validation-FPR | elevated-threat operation |
| L24 balanced | 24 | `lin8192_s35_compact` | 2% validation-FPR | reduced-telemetry fallback |

Direct encrypted dot-product inference is the real-time path. Packing is retained only as a communication-saving, delay-tolerant option because it reduced bytes per flow but substantially increased latency and deadline violations.

## Reproduce

Read `docs/REPRODUCIBILITY.md`. The raw dataset is not included; expected names and hashes are in `data/`.

## Paper evidence

- `tables/final/`: paper-ready numeric tables.
- `figures/final/`: selected 1200-DPI figures.
- `paper/CLAIMS_TO_EVIDENCE.md`: claim-to-artifact mapping.
- `docs/RESULTS_SUMMARY.md`: canonical results and interpretation.
- `results/`: raw and summarized evidence from all completed stages.

## Completion gates

- Phase 1: `READY_FOR_PHASE_2`
- Phase 2A: `READY_FOR_PHASE2B`
- Phase 2B targeted: `READY_FOR_PHASE2C_LINEAR`
- Phase 2C workload replay: 330/330 completed runs

The Phase 2C gate text mentions a possible future SDN integration. That integration was not performed and is outside the claims of this repository.

[![DOI](https://zenodo.org/badge/1310554156.svg)](https://doi.org/10.5281/zenodo.21622747)
