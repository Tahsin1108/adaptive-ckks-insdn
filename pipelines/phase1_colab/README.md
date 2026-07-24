# Adaptive CKKS InSDN — Colab Pipeline

This package is a modular, checkpointed, reproducible pipeline for the conference-paper project:

**Threat- and Load-Adaptive CKKS Inference for Privacy-Preserving Intrusion Detection in SDN-Enabled 6G Edge Networks**

## Main properties

- Runs directly in Google Colab.
- Stores outputs and checkpoints in Google Drive.
- Uses separate scripts for each pipeline section.
- Resumes completed sections automatically.
- Records raw-file SHA-256 hashes, configuration hashes, package versions, model metadata, and generated-file hashes.
- Trains plaintext CKKS-compatible baselines before CKKS implementation.
- Exports a low-depth linear detector and a square-activation MLP for Phase 2.

## Expected InSDN files

The dataset folder must contain:

- `Normal_data.csv`
- `OVS.csv`
- `metasploitable-2.csv`

The scripts search recursively, so these files may be inside nested folders.

## Recommended Google Drive layout

```text
MyDrive/
├── datasets/
│   └── InSDN_DatasetCSV/
│       ├── Normal_data.csv
│       ├── OVS.csv
│       └── metasploitable-2.csv
└── Adaptive_CKKS_InSDN/
```

## Colab commands

### 1. Upload and extract this package

```python
from google.colab import files
uploaded = files.upload()
```

Then:

```bash
!unzip -q Adaptive_CKKS_InSDN_Colab.zip -d /content/
%cd /content/Adaptive_CKKS_InSDN_Colab
```

### 2. Run the pipeline

```bash
!python colab_bootstrap.py \
  --data-root "/content/drive/MyDrive/datasets/InSDN_DatasetCSV" \
  --project-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN"
```

The bootstrap script mounts Google Drive, installs dependencies, and executes all sections.

## Useful options

Run only through a section:

```bash
!python colab_run.py \
  --data-root "/content/drive/MyDrive/datasets/InSDN_DatasetCSV" \
  --project-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN" \
  --stop-after section_04_linear
```

Force one section to rebuild:

```bash
!python colab_run.py \
  --data-root "/content/drive/MyDrive/datasets/InSDN_DatasetCSV" \
  --project-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN" \
  --force-section section_05_neural
```

Run without Google Drive mounting:

```bash
!python colab_run.py \
  --data-root "/content/InSDN_DatasetCSV" \
  --project-root "/content/Adaptive_CKKS_InSDN" \
  --no-mount-drive
```

Enable the optional TenSEAL linear smoke test:

```bash
!pip install tenseal
!python colab_run.py \
  --data-root "/content/drive/MyDrive/datasets/InSDN_DatasetCSV" \
  --project-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN" \
  --run-ckks-smoke-test
```

## Runtime output structure

```text
Adaptive_CKKS_InSDN/
├── checkpoints/
├── logs/
├── manifests/
├── 01_setup/
├── 02_audit/
├── 03_preprocessing/
├── 04_linear/
├── 05_neural/
├── 06_export/
└── shared/
```

## Completion gate

The main completion file is:

```text
06_export/phase1_gate.json
```

Proceed to CKKS Phase 2 only when it reports:

```json
{"status": "READY_FOR_PHASE_2"}
```
