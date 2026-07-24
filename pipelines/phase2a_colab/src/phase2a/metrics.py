from __future__ import annotations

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


def threshold_max_macro_f1(y_true, probabilities) -> float:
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


def threshold_for_target_fpr(y_true, probabilities, target_fpr) -> float:
    normal_scores = probabilities[y_true == 0]
    if len(normal_scores) == 0:
        return 0.5
    return float(np.quantile(normal_scores, 1.0 - target_fpr))


def binary_metrics(y_true, probabilities, threshold) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_attack": float(
            precision_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "recall_attack": float(
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0,
            )
        ),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
