from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .checkpoints import CheckpointManager
from .ckks import create_context
from .config import CKKSProfile, Phase2BConfig
from .data import FrozenModel, load_phase1_data
from .inference import (
    encrypted_linear_single,
    encrypted_square_single,
)
from .io_utils import sha256_file
from .memory import PeakRSSMonitor
from .metrics import fidelity_summary


def _run_model_context(
    config: Phase2BConfig,
    model: FrozenModel,
    context_profile: CKKSProfile,
    X: np.ndarray,
    y: np.ndarray,
    families: np.ndarray,
    indices: np.ndarray,
    output_path: Path,
    logger,
):
    build = create_context(context_profile)
    if build.context is None:
        pd.DataFrame(
            [
                {
                    "context_id": context_profile.context_id,
                    "model_id": model.model_id,
                    "success": False,
                    "error": build.metadata.get("error"),
                }
            ]
        ).to_csv(output_path, index=False)
        return

    rows = []
    with PeakRSSMonitor() as monitor:
        for position, index in enumerate(indices):
            x = X[index, : model.feature_count]
            started = time.perf_counter()
            if model.family == "linear":
                encrypted, result = encrypted_linear_single(
                    build.context, x, model.weights, model.bias
                )
            else:
                encrypted, result = encrypted_square_single(
                    build.context,
                    x,
                    model.fc1_weight,
                    model.fc1_bias,
                    model.fc2_weight,
                    model.fc2_bias,
                )
            total_seconds = time.perf_counter() - started

            decrypt_started = time.perf_counter()
            decrypted = float(result.decrypt()[0])
            decrypt_seconds = time.perf_counter() - decrypt_started
            plain = float(model.plain_test_logits[index])

            row = {
                "success": True,
                "context_id": context_profile.context_id,
                "model_id": model.model_id,
                "sample_position": position,
                "test_index": int(index),
                "true_label": int(y[index]),
                "attack_family": str(families[index]),
                "plain_logit": plain,
                "encrypted_logit": decrypted,
                "signed_error": decrypted - plain,
                "abs_error": abs(decrypted - plain),
                "total_encrypt_evaluate_seconds": total_seconds,
                "decrypt_seconds": decrypt_seconds,
                "input_ciphertext_bytes": len(encrypted.serialize()),
                "output_ciphertext_bytes": len(result.serialize()),
            }
            for policy, threshold in model.logit_thresholds.items():
                plain_pred = int(plain >= threshold)
                encrypted_pred = int(decrypted >= threshold)
                row[f"plain_pred__{policy}"] = plain_pred
                row[f"encrypted_pred__{policy}"] = encrypted_pred
                row[f"flip__{policy}"] = int(
                    plain_pred != encrypted_pred
                )
                row[f"fp_flip__{policy}"] = int(
                    plain_pred == 0
                    and encrypted_pred == 1
                    and y[index] == 0
                )
                row[f"fn_flip__{policy}"] = int(
                    plain_pred == 1
                    and encrypted_pred == 0
                    and y[index] == 1
                )
            rows.append(row)
            if (
                (position + 1) % config.progress_interval == 0
                or position + 1 == len(indices)
            ):
                logger.info(
                    "%s / %s: %d/%d encrypted samples",
                    model.model_id,
                    context_profile.context_id,
                    position + 1,
                    len(indices),
                )

    frame = pd.DataFrame(rows)
    frame["peak_rss_delta_bytes_combination"] = (
        monitor.peak_delta_bytes
    )
    frame.to_csv(output_path, index=False)


def run_fidelity_stage(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
    family: str,
) -> dict[str, Any]:
    is_linear = family == "linear"
    output = config.output_root / (
        "03_linear_fidelity" if is_linear else "05_square_fidelity"
    )
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    samples = np.load(
        config.output_root
        / "01_profiles"
        / "fidelity_sample_indices.npz"
    )
    models = [data.L24, data.L32] if is_linear else [data.S16]
    contexts = (
        config.linear_contexts if is_linear else config.square_contexts
    )

    generated = []
    for model in models:
        indices = samples[f"{model.model_id}_indices"]
        for context_profile in contexts:
            name = (
                f"{family}_fidelity__{model.model_id}"
                f"__{context_profile.context_id}"
            )
            result_path = output / (
                f"{model.model_id}__{context_profile.context_id}.csv"
            )
            signature = {
                **config.as_dict(),
                "model_id": model.model_id,
                "context": context_profile.as_dict(),
                "processed_arrays_sha256": sha256_file(
                    config.phase1_root
                    / "shared"
                    / "processed_arrays.npz"
                ),
            }
            if checkpoints.valid(name, signature, [result_path]):
                logger.info(
                    "%s checkpoint valid; skipping.", name
                )
            else:
                logger.info("Starting %s", name)
                _run_model_context(
                    config,
                    model,
                    context_profile,
                    data.X_test,
                    data.y_test,
                    data.family_test,
                    indices,
                    result_path,
                    logger,
                )
                checkpoints.mark(
                    name,
                    signature,
                    [result_path],
                )
            generated.append(result_path)

    combined = []
    for path in generated:
        frame = pd.read_csv(path)
        if "success" in frame.columns:
            combined.append(frame)
    combined_path = output / f"{family}_fidelity_all.csv"
    pd.concat(combined, ignore_index=True).to_csv(
        combined_path, index=False
    )
    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }


def summarize_fidelity(frame: pd.DataFrame) -> pd.DataFrame:
    base_columns = [
        "model_id",
        "context_id",
        "samples",
        "logit_mae",
        "logit_rmse",
        "logit_max_abs_error",
        "logit_mean_signed_error",
        "logit_std_error",
        "mean_total_seconds",
        "p95_total_seconds",
        "mean_decrypt_seconds",
        "mean_input_ciphertext_bytes",
        "mean_output_ciphertext_bytes",
        "peak_rss_delta_bytes",
    ]
    rows = []
    successes = frame[frame["success"].eq(True)].copy()
    for (model_id, context_id), group in successes.groupby(
        ["model_id", "context_id"]
    ):
        row = {
            "model_id": model_id,
            "context_id": context_id,
            "samples": len(group),
            **fidelity_summary(
                group["plain_logit"],
                group["encrypted_logit"],
            ),
            "mean_total_seconds": float(
                group["total_encrypt_evaluate_seconds"].mean()
            ),
            "p95_total_seconds": float(
                group["total_encrypt_evaluate_seconds"].quantile(0.95)
            ),
            "mean_decrypt_seconds": float(
                group["decrypt_seconds"].mean()
            ),
            "mean_input_ciphertext_bytes": float(
                group["input_ciphertext_bytes"].mean()
            ),
            "mean_output_ciphertext_bytes": float(
                group["output_ciphertext_bytes"].mean()
            ),
            "peak_rss_delta_bytes": int(
                group["peak_rss_delta_bytes_combination"].max()
            ),
        }
        flip_columns = [
            column for column in group.columns
            if column.startswith("flip__")
        ]
        for column in flip_columns:
            policy = column.split("__", 1)[1]
            row[f"agreement__{policy}"] = float(
                1.0 - group[column].mean()
            )
            row[f"flips__{policy}"] = int(group[column].sum())
            row[f"fp_flips__{policy}"] = int(
                group[f"fp_flip__{policy}"].sum()
            )
            row[f"fn_flips__{policy}"] = int(
                group[f"fn_flip__{policy}"].sum()
            )
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=base_columns)
    return pd.DataFrame(rows)
