# Adaptive CKKS InSDN — Phase 2B

This package performs fixed CKKS encrypted-inference benchmarking after
Phase 2A validation.

## What it benchmarks

### Frozen plaintext profiles

- `L24_BALANCED_2PCT`
- `L32_STRICT_1PCT`
- `L32_HIGH_RECALL_2PCT`
- `L32_MAX_MACRO_F1`
- `S16_SQUARE_MAX_MACRO_F1` as an experimental nonlinear baseline

### CKKS experiments

- Context creation and default 128-bit-security acceptance
- Approximation scales
- Coefficient-modulus chains
- Individual encrypted flow inference
- True multi-flow SIMD packing
- Encoding/encryption/evaluation/decryption latency
- Throughput
- Ciphertext bytes per batch and per flow
- Public/evaluation-context size
- Peak process RSS
- Plaintext-versus-encrypted logit error
- Prediction agreement and prediction flips
- Per-family fidelity

## Important scope statement

The square-activation MLP was not the strongest plaintext detector in Phase 1.
It is therefore treated as an **experimental nonlinear CKKS feasibility
baseline**, not assumed to be the final accurate escalation model.

## Input artifacts

The package reads the existing Phase 1 and Phase 2A results:

```text
Adaptive_CKKS_InSDN_Results/
├── shared/processed_arrays.npz
├── 04_linear/linear_feature_sweep.csv
├── 04_linear/linear_models.joblib
├── 05_neural/best_square.json
├── 06_export/best_square_mlp_export.npz
└── Phase2_CKKS/phase2a_gate.json
```

## Output structure

```text
Adaptive_CKKS_InSDN_Results/
└── Phase2_CKKS/
    └── Phase2B/
        ├── checkpoints/
        ├── logs/
        ├── manifests/
        ├── 01_profiles/
        ├── 02_context_validation/
        ├── 03_linear_fidelity/
        ├── 04_linear_packing/
        ├── 05_square_fidelity/
        ├── 06_square_packing/
        ├── 07_statistics/
        ├── tables/
        ├── figures/
        ├── final_profiles/
        └── phase2b_gate.json
```

## Colab setup

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd /content/drive/MyDrive/Adaptive_CKKS_InSDN_Phase2B_Colab
```

```python
!pip install -q -r requirements_phase2b.txt
```

## Recommended execution sequence

### 1. Freeze profiles

```python
!python phase2b_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --preset quick \
  --stop-after profile_freeze
```

### 2. Validate CKKS contexts

```python
!python phase2b_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --preset quick \
  --stop-after context_validation
```

### 3. Run a quick end-to-end benchmark

```python
!python phase2b_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --preset quick
```

### 4. Run the final benchmark

After the quick run succeeds:

```python
!python phase2b_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --preset full \
  --force-all
```

The full preset uses larger fidelity samples and more benchmark repetitions.

## Presets

| Preset | Fidelity samples | Repeats | Linear batches | Square batches |
|---|---:|---:|---|---|
| quick | 48 | 3 | 1, 8, 32 | 1, 4 |
| full | 192 | 10 | 1, 8, 16, 32, 64 | 1, 4, 8, 16 |

## Resume behavior

Every model/context and packing/context combination has its own checkpoint.
Re-running the same preset resumes incomplete work.

## Completion gate

```text
Phase2_CKKS/Phase2B/phase2b_gate.json
```

A successful full run should report either:

```json
{"status": "READY_FOR_PHASE2C"}
```

or, when the linear profiles succeed but the experimental square profile does
not satisfy the fidelity gate:

```json
{"status": "READY_FOR_PHASE2C_LINEAR_ONLY"}
```
