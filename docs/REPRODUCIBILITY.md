# Reproducibility guide

## Execution environment

The project was run from a Windows workstation through Google Colab. Heavy training and CKKS computation execute in the Colab runtime; results are written to Google Drive. Native Linux/Mininet execution is not required and was not part of the reported experiment.

## 1. Prepare the dataset

Place `Normal_data.csv`, `OVS.csv`, and `metasploitable-2.csv` under one directory. Verify the hashes in `data/raw_file_sha256.json`.

## 2. Phase 1

Upload `pipelines/phase1_colab/` to Colab and run:

```bash
python colab_run.py \
  --data-root "/content/drive/MyDrive/<dataset-folder>" \
  --project-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results"
```

The canonical gate is `06_export/phase1_gate.json`.

## 3. Phase 2A

```bash
python phase2a_run.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive
```

## 4. Phase 2B context screen

Run `scripts/phase2b_context_screen_colab.py` with the completed results root. This broad screen includes the square-activation feasibility baseline and rejected CKKS contexts.

## 5. Phase 2B targeted confirmation

```bash
python scripts/phase2b_targeted_colab.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --no-mount-drive
```

The canonical final encrypted evidence uses 256 threshold-focused samples and 15 timing repetitions.

## 6. Phase 2C workload replay

```bash
python scripts/phase2c_workload_replay_colab.py \
  --phase1-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results" \
  --output-root "/content/drive/MyDrive/Adaptive_CKKS_InSDN_Results/Phase2_CKKS/Phase2C_Adaptive" \
  --no-mount-drive \
  --preset full
```

This produces six scenarios × five seeds × eleven policies = 330 paired runs. Arrival timestamps/scenarios are synthetic; flow identities, labels, logits, signed CKKS errors, latency samples, and ciphertext sizes come from the completed InSDN and Phase 2B experiments.

## Verification

```bash
python scripts/verify_repository.py
```

## Non-claims

Do not describe the workload replay as a live SDN deployment, packet-level OpenFlow test, or physical 6G experiment.
