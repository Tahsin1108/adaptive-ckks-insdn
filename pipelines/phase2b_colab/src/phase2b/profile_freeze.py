from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .checkpoints import CheckpointManager
from .config import Phase2BConfig
from .data import load_phase1_data
from .io_utils import atomic_json_dump, sha256_file
from .metrics import binary_metrics_from_logits
from .sampling import select_fidelity_indices


def _model_dict(model):
    return {
        "model_id": model.model_id,
        "source_model_key": model.source_model_key,
        "family": model.family,
        "feature_count": model.feature_count,
        "feature_names": model.feature_names,
        "probability_thresholds": model.probability_thresholds,
        "logit_thresholds": model.logit_thresholds,
    }


def run_profile_freeze(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output = config.output_root / "01_profiles"
    output.mkdir(parents=True, exist_ok=True)
    profiles_path = output / "frozen_profiles.json"
    samples_path = output / "fidelity_sample_indices.npz"
    plain_metrics_path = output / "plaintext_profile_metrics.json"

    source_paths = [
        config.phase1_root / "shared" / "processed_arrays.npz",
        config.phase1_root / "04_linear" / "linear_feature_sweep.csv",
        config.phase1_root / "04_linear" / "linear_models.joblib",
        config.phase1_root
        / "06_export"
        / "best_square_mlp_export.npz",
        config.phase1_root / "Phase2_CKKS" / "phase2a_gate.json",
    ]
    signature = {
        **config.as_dict(),
        "source_hashes": {
            str(path.relative_to(config.phase1_root)): sha256_file(path)
            for path in source_paths
        },
    }
    required = [profiles_path, samples_path, plain_metrics_path]
    if checkpoints.valid("profile_freeze", signature, required):
        logger.info("Profile freeze checkpoint valid; skipping.")
        return {"status": "skipped", "profiles": str(profiles_path)}

    import json
    phase2a_gate = json.loads(
        (
            config.phase1_root
            / "Phase2_CKKS"
            / "phase2a_gate.json"
        ).read_text(encoding="utf-8")
    )
    if phase2a_gate.get("status") != "READY_FOR_PHASE2B":
        raise RuntimeError(
            "Phase 2A gate is not READY_FOR_PHASE2B."
        )

    data = load_phase1_data(config.phase1_root)
    models = [data.L24, data.L32, data.S16]

    profile_payload = {
        "phase2a_status": phase2a_gate["status"],
        "models": [_model_dict(model) for model in models],
        "operational_profiles": {
            "L24_BALANCED_2PCT": {
                "model_id": data.L24.model_id,
                "threshold_policy": "target_fpr_2pct",
            },
            "L32_STRICT_1PCT": {
                "model_id": data.L32.model_id,
                "threshold_policy": "target_fpr_1pct",
            },
            "L32_HIGH_RECALL_2PCT": {
                "model_id": data.L32.model_id,
                "threshold_policy": "target_fpr_2pct",
            },
            "L32_MAX_MACRO_F1": {
                "model_id": data.L32.model_id,
                "threshold_policy": "max_macro_f1",
            },
            "S16_SQUARE_MAX_MACRO_F1": {
                "model_id": data.S16.model_id,
                "threshold_policy": "max_macro_f1",
                "role": "experimental_nonlinear_feasibility_baseline",
            },
        },
        "methodological_note": (
            "S16 is benchmarked for CKKS feasibility but is not assumed "
            "to be more accurate than the linear profiles."
        ),
    }
    atomic_json_dump(profile_payload, profiles_path)

    metrics_payload = {}
    for model in models:
        metrics_payload[model.model_id] = {}
        for policy, threshold in model.logit_thresholds.items():
            metrics_payload[model.model_id][policy] = (
                binary_metrics_from_logits(
                    data.y_test,
                    model.plain_test_logits,
                    threshold,
                )
            )
    atomic_json_dump(metrics_payload, plain_metrics_path)

    idx24 = select_fidelity_indices(
        data.y_test,
        data.L24.plain_test_logits,
        list(data.L24.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed,
    )
    idx32 = select_fidelity_indices(
        data.y_test,
        data.L32.plain_test_logits,
        list(data.L32.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed + 1,
    )
    idx16 = select_fidelity_indices(
        data.y_test,
        data.S16.plain_test_logits,
        list(data.S16.logit_thresholds.values()),
        config.fidelity_samples,
        config.seed + 2,
    )
    np.savez_compressed(
        samples_path,
        L24_indices=idx24,
        L32_indices=idx32,
        S16_indices=idx16,
    )

    checkpoints.mark(
        "profile_freeze",
        signature,
        required,
        metadata={
            "L24_model": data.L24.source_model_key,
            "L32_model": data.L32.source_model_key,
            "fidelity_samples": config.fidelity_samples,
        },
    )
    return {
        "status": "completed",
        "profiles": str(profiles_path),
        "samples": str(samples_path),
    }
