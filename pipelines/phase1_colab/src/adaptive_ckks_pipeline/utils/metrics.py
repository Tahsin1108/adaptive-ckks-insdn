from __future__ import annotations

import math
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "precision_attack": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_attack": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
    }


def threshold_max_macro_f1(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    candidates = np.unique(
        np.quantile(probabilities, np.linspace(0.001, 0.999, 1000))
    )
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidates:
        score = f1_score(
            y_true,
            probabilities >= threshold,
            average="macro",
            zero_division=0,
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def threshold_for_target_fpr(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    target_fpr: float,
) -> float:
    negatives = np.sort(probabilities[y_true == 0])
    if len(negatives) == 0:
        return 0.5
    return float(np.quantile(negatives, 1.0 - target_fpr))


def probability_to_logit(probability: float) -> float:
    p = min(max(float(probability), 1e-15), 1.0 - 1e-15)
    return float(math.log(p / (1.0 - p)))
