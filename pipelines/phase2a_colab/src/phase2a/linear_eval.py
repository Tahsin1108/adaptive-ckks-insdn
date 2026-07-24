from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import Phase2AConfig
from .data_pipeline import PreparedData
from .metrics import (
    binary_metrics,
    threshold_for_target_fpr,
    threshold_max_macro_f1,
)


def train_and_evaluate_linear(
    prepared: PreparedData,
    config: Phase2AConfig,
    context: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    validation_rows = []
    registry = {}

    for feature_count in config.feature_counts:
        count = min(feature_count, prepared.X_train.shape[1])
        for C in config.c_values:
            model = LogisticRegression(
                C=C,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
            )
            started = time.perf_counter()
            model.fit(prepared.X_train[:, :count], prepared.y_train)
            train_seconds = time.perf_counter() - started
            val_probabilities = model.predict_proba(
                prepared.X_val[:, :count]
            )[:, 1]
            threshold = threshold_max_macro_f1(
                prepared.y_val, val_probabilities
            )
            metrics = binary_metrics(
                prepared.y_val, val_probabilities, threshold
            )
            key = f"k{count}_C{C}"
            registry[key] = {
                "model": model,
                "feature_count": count,
                "C": C,
                "train_seconds": train_seconds,
                "val_probabilities": val_probabilities,
            }
            validation_rows.append(
                {
                    **context,
                    "model_key": key,
                    "feature_count": count,
                    "C": C,
                    "train_seconds": train_seconds,
                    **{
                        f"val_{name}": value
                        for name, value in metrics.items()
                    },
                }
            )

    validation = pd.DataFrame(validation_rows)

    output_rows = []
    selected = {}
    for feature_count in config.feature_counts:
        count = min(feature_count, prepared.X_train.shape[1])
        candidates = validation[
            validation["feature_count"].eq(count)
        ].sort_values(
            ["val_macro_f1", "val_fpr", "val_pr_auc"],
            ascending=[False, True, False],
        )
        best = candidates.iloc[0]
        model_key = str(best["model_key"])
        bundle = registry[model_key]
        model = bundle["model"]
        val_probabilities = bundle["val_probabilities"]
        test_probabilities = model.predict_proba(
            prepared.X_test[:, :count]
        )[:, 1]

        policies = {
            "max_macro_f1": threshold_max_macro_f1(
                prepared.y_val, val_probabilities
            ),
        }
        for target in config.threshold_targets:
            policies[f"target_fpr_{int(target * 100)}pct"] = (
                threshold_for_target_fpr(
                    prepared.y_val,
                    val_probabilities,
                    target,
                )
            )

        for policy, threshold in policies.items():
            val_metrics = binary_metrics(
                prepared.y_val, val_probabilities, threshold
            )
            test_metrics = binary_metrics(
                prepared.y_test, test_probabilities, threshold
            )
            output_rows.append(
                {
                    **context,
                    "model_key": model_key,
                    "feature_count": count,
                    "C": float(bundle["C"]),
                    "threshold_policy": policy,
                    "threshold": float(threshold),
                    **{
                        f"val_{name}": value
                        for name, value in val_metrics.items()
                    },
                    **{
                        f"test_{name}": value
                        for name, value in test_metrics.items()
                    },
                }
            )

        selected[str(count)] = {
            "model_key": model_key,
            "C": float(bundle["C"]),
            "selected_features": prepared.selected_features[:count],
        }

    return pd.DataFrame(output_rows), {
        "selected_models": selected,
        "validation_grid": validation.to_dict(orient="records"),
    }
