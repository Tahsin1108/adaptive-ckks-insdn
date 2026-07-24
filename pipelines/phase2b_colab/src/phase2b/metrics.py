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


def probability_to_logit(probability: float) -> float:
    p = min(max(float(probability), 1e-15), 1.0 - 1e-15)
    return float(np.log(p / (1.0 - p)))


def sigmoid(logits):
    logits = np.asarray(logits, dtype=np.float64)
    positive = logits >= 0
    result = np.empty_like(logits)
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_x = np.exp(logits[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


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


def binary_metrics_from_logits(y_true, logits, logit_threshold) -> dict:
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = sigmoid(logits)
    predictions = (logits >= logit_threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true, predictions, average="weighted", zero_division=0
            )
        ),
        "precision_attack": float(
            precision_score(
                y_true, predictions, pos_label=1, zero_division=0
            )
        ),
        "recall_attack": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fidelity_summary(plain, encrypted) -> dict:
    plain = np.asarray(plain, dtype=np.float64)
    encrypted = np.asarray(encrypted, dtype=np.float64)
    error = encrypted - plain
    return {
        "logit_mae": float(np.mean(np.abs(error))),
        "logit_rmse": float(np.sqrt(np.mean(error ** 2))),
        "logit_max_abs_error": float(np.max(np.abs(error))),
        "logit_mean_signed_error": float(np.mean(error)),
        "logit_std_error": float(np.std(error, ddof=1))
        if len(error) > 1 else 0.0,
    }
