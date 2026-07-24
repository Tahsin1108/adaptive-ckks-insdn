from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.io_utils import atomic_json_dump, sha256_file
from ..utils.metrics import (
    binary_metrics,
    threshold_for_target_fpr,
    threshold_max_macro_f1,
)
from ..utils.repro import seed_everything


SECTION = "section_04_linear"


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    arrays_path = paths.shared / "processed_arrays.npz"
    sweep_path = paths.linear / "linear_feature_sweep.csv"
    models_path = paths.linear / "linear_models.joblib"
    best_path = paths.linear / "best_linear_result.json"
    best_bundle_path = paths.linear / "best_linear_bundle.joblib"

    payload = {
        **config.as_serializable_dict(),
        "processed_arrays_sha256": sha256_file(arrays_path),
    }
    required = [
        sweep_path,
        models_path,
        best_path,
        best_bundle_path,
    ]
    if checkpoints.is_valid(SECTION, payload, required):
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {"status": "skipped", "best_result": str(best_path)}

    arrays = np.load(arrays_path, allow_pickle=True)
    X_train = arrays["X_train"]
    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    feature_names = arrays["selected_feature_names"].tolist()

    rows = []
    registry = {}
    for requested_count in config.selected_feature_counts:
        feature_count = min(requested_count, X_train.shape[1])
        for seed in config.seeds:
            seed_everything(seed)
            for C in (0.1, 1.0, 10.0):
                model = LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                )
                started = time.perf_counter()
                model.fit(
                    X_train[:, :feature_count],
                    y_train,
                )
                train_seconds = time.perf_counter() - started

                val_probabilities = model.predict_proba(
                    X_val[:, :feature_count]
                )[:, 1]
                threshold = threshold_max_macro_f1(
                    y_val,
                    val_probabilities,
                )
                target_fpr_threshold = threshold_for_target_fpr(
                    y_val,
                    val_probabilities,
                    config.target_fpr,
                )
                validation_metrics = binary_metrics(
                    y_val,
                    val_probabilities,
                    threshold,
                )
                target_fpr_metrics = binary_metrics(
                    y_val,
                    val_probabilities,
                    target_fpr_threshold,
                )

                key = (
                    f"k{feature_count}_seed{seed}_C{C}"
                )
                registry[key] = {
                    "model": model,
                    "feature_count": feature_count,
                    "seed": seed,
                    "C": C,
                    "threshold_macro_f1": threshold,
                    "threshold_target_fpr": target_fpr_threshold,
                }
                rows.append({
                    "model_key": key,
                    "feature_count": feature_count,
                    "seed": seed,
                    "C": C,
                    "train_seconds": train_seconds,
                    **{
                        f"val_{name}": value
                        for name, value in validation_metrics.items()
                    },
                    "val_target_fpr_threshold": target_fpr_threshold,
                    "val_macro_f1_at_target_fpr": (
                        target_fpr_metrics["macro_f1"]
                    ),
                    "val_fpr_at_target_fpr": (
                        target_fpr_metrics["fpr"]
                    ),
                })

    sweep = pd.DataFrame(rows).sort_values(
        ["val_macro_f1", "val_fpr", "feature_count"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    sweep.to_csv(sweep_path, index=False)
    joblib.dump(registry, models_path)

    best_row = sweep.iloc[0].to_dict()
    key = str(best_row["model_key"])
    bundle = registry[key]
    model = bundle["model"]
    feature_count = int(bundle["feature_count"])
    threshold = float(bundle["threshold_macro_f1"])
    test_probabilities = model.predict_proba(
        X_test[:, :feature_count]
    )[:, 1]
    test_metrics = binary_metrics(
        y_test,
        test_probabilities,
        threshold,
    )
    best_payload = {
        "model_key": key,
        "feature_count": feature_count,
        "feature_names": feature_names[:feature_count],
        "threshold": threshold,
        "validation_row": best_row,
        "test_metrics": test_metrics,
    }
    atomic_json_dump(best_payload, best_path)
    joblib.dump(
        {
            **bundle,
            "feature_names": feature_names[:feature_count],
            "test_probabilities": test_probabilities,
            "test_metrics": test_metrics,
        },
        best_bundle_path,
    )

    checkpoints.mark_done(
        SECTION,
        payload,
        required,
        metadata=best_payload,
    )
    return {
        "status": "completed",
        "best_model_key": key,
        "test_metrics": test_metrics,
    }
