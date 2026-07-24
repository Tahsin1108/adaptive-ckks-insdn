from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .metrics import (
    probability_to_logit,
    threshold_for_target_fpr,
    threshold_max_macro_f1,
)


@dataclass
class FrozenModel:
    model_id: str
    source_model_key: str
    family: str
    feature_count: int
    feature_names: list[str]
    weights: np.ndarray | None
    bias: float | None
    fc1_weight: np.ndarray | None
    fc1_bias: np.ndarray | None
    fc2_weight: np.ndarray | None
    fc2_bias: np.ndarray | None
    probability_thresholds: dict[str, float]
    logit_thresholds: dict[str, float]
    plain_val_logits: np.ndarray
    plain_test_logits: np.ndarray


@dataclass
class Phase1Data:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    family_test: np.ndarray
    feature_names: list[str]
    L24: FrozenModel
    L32: FrozenModel
    S16: FrozenModel


def _choose_linear_model(
    sweep: pd.DataFrame,
    registry: dict,
    feature_count: int,
):
    candidates = sweep[sweep["feature_count"].eq(feature_count)].sort_values(
        ["val_macro_f1", "val_fpr", "val_pr_auc", "seed"],
        ascending=[False, True, False, True],
    )
    row = candidates.iloc[0]
    key = str(row["model_key"])
    return key, registry[key]["model"]


def _linear_frozen(
    model_id: str,
    source_model_key: str,
    model,
    feature_count: int,
    feature_names: list[str],
    X_val,
    X_test,
    y_val,
):
    val_logits = model.decision_function(X_val[:, :feature_count])
    test_logits = model.decision_function(X_test[:, :feature_count])
    val_prob = model.predict_proba(X_val[:, :feature_count])[:, 1]
    thresholds = {
        "max_macro_f1": threshold_max_macro_f1(y_val, val_prob),
        "target_fpr_1pct": threshold_for_target_fpr(y_val, val_prob, 0.01),
        "target_fpr_2pct": threshold_for_target_fpr(y_val, val_prob, 0.02),
    }
    return FrozenModel(
        model_id=model_id,
        source_model_key=source_model_key,
        family="linear",
        feature_count=feature_count,
        feature_names=feature_names[:feature_count],
        weights=model.coef_.reshape(-1).astype(np.float64),
        bias=float(model.intercept_.reshape(-1)[0]),
        fc1_weight=None,
        fc1_bias=None,
        fc2_weight=None,
        fc2_bias=None,
        probability_thresholds=thresholds,
        logit_thresholds={
            name: probability_to_logit(value)
            for name, value in thresholds.items()
        },
        plain_val_logits=val_logits.astype(np.float64),
        plain_test_logits=test_logits.astype(np.float64),
    )


def load_phase1_data(phase1_root: Path) -> Phase1Data:
    arrays = np.load(
        phase1_root / "shared" / "processed_arrays.npz",
        allow_pickle=True,
    )
    X_train = arrays["X_train"]
    X_val = arrays["X_val"]
    X_test = arrays["X_test"]
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    family_test = arrays["family_test"]
    feature_names = arrays["selected_feature_names"].tolist()

    sweep = pd.read_csv(
        phase1_root / "04_linear" / "linear_feature_sweep.csv"
    )
    registry = joblib.load(
        phase1_root / "04_linear" / "linear_models.joblib"
    )
    key24, model24 = _choose_linear_model(sweep, registry, 24)
    key32, model32 = _choose_linear_model(sweep, registry, 32)

    L24 = _linear_frozen(
        "L24", key24, model24, 24, feature_names, X_val, X_test, y_val
    )
    L32 = _linear_frozen(
        "L32", key32, model32, 32, feature_names, X_val, X_test, y_val
    )

    square = np.load(
        phase1_root / "06_export" / "best_square_mlp_export.npz",
        allow_pickle=True,
    )
    square_features = square["feature_names"].tolist()
    fc1_weight = square["fc1_weight"].astype(np.float64)
    fc1_bias = square["fc1_bias"].astype(np.float64)
    fc2_weight = square["fc2_weight"].astype(np.float64)
    fc2_bias = square["fc2_bias"].astype(np.float64)
    square_probability_threshold = float(
        square["threshold_probability"].reshape(-1)[0]
    )

    def square_logits(X):
        hidden = (
            X[:, : len(square_features)].astype(np.float64)
            @ fc1_weight.T
            + fc1_bias
        )
        return (
            (hidden * hidden) @ fc2_weight.T + fc2_bias
        ).reshape(-1)

    S16 = FrozenModel(
        model_id="S16",
        source_model_key="best_square_mlp_export",
        family="square",
        feature_count=len(square_features),
        feature_names=square_features,
        weights=None,
        bias=None,
        fc1_weight=fc1_weight,
        fc1_bias=fc1_bias,
        fc2_weight=fc2_weight,
        fc2_bias=fc2_bias,
        probability_thresholds={
            "max_macro_f1": square_probability_threshold
        },
        logit_thresholds={
            "max_macro_f1": probability_to_logit(
                square_probability_threshold
            )
        },
        plain_val_logits=square_logits(X_val),
        plain_test_logits=square_logits(X_test),
    )

    return Phase1Data(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        family_test=family_test,
        feature_names=feature_names,
        L24=L24,
        L32=L32,
        S16=S16,
    )
