# Adaptive CKKS InSDN — Phase 2A Colab Package

This package performs the two validation tasks required before full CKKS benchmarking:

1. **Port-feature ablation**
2. **Independent block-grouped repeated holdout validation**

It reads the completed Phase 1 artifacts and writes all new results under:

```text
Adaptive_CKKS_InSDN_Results/
└── Phase2_CKKS/
    ├── checkpoints/
    ├── logs/
    ├── manifests/
    ├── 01_port_ablation/
    ├── 02_grouped_split_validation/
    ├── 03_statistics/
    ├── figures/
    ├── tables/
    └── phase2a_gate.json
```

## Required Phase 1 files

The Phase 1 results folder must contain:

```text
shared/cleaned_dataset.parquet
03_preprocessing/split_assignments.csv.gz
```

## Colab execution

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd /content/drive/MyDrive/Adaptive_CKKS_InSDN_Phase2A_Colab
```

```python
!pip install -q -r requirements_phase2a.txt
```

```python
!python phase2a_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive
```

The default output folder is:

```text
/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results/Phase2_CKKS
```

## Run one stage at a time

Port ablation only:

```python
!python phase2a_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --stop-after port_ablation
```

Grouped validation through five split seeds:

```python
!python phase2a_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --stop-after grouped_validation
```

Optional square-MLP port ablation:

```python
!python phase2a_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive \
  --include-square-ablation \
  --force-section port_ablation
```

## Resume behavior

Each port-ablation variant and each grouped split has its own checkpoint. Re-running the same command skips valid completed work.

## Completion gate

Open:

```text
Phase2_CKKS/phase2a_gate.json
```

Expected status:

```json
{"status": "READY_FOR_PHASE2B"}
```
