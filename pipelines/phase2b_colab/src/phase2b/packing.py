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
    build_linear_batch_matrix,
    build_square_batch_matrices,
    encrypted_linear_batch,
    encrypted_square_batch,
)
from .io_utils import sha256_file
from .memory import PeakRSSMonitor


def _linear_plain(model, X):
    return X[:, : model.feature_count].astype(np.float64) @ model.weights + model.bias


def _square_plain(model, X):
    X = X[:, : model.feature_count].astype(np.float64)
    hidden = X @ model.fc1_weight.T + model.fc1_bias
    return (
        (hidden * hidden) @ model.fc2_weight.T + model.fc2_bias
    ).reshape(-1)


def _benchmark_combination(
    config: Phase2BConfig,
    model: FrozenModel,
    context_profile: CKKSProfile,
    X_batch: np.ndarray,
    batch_size: int,
    logger,
):
    build = create_context(context_profile)
    if build.context is None:
        return pd.DataFrame(
            [
                {
                    "success": False,
                    "model_id": model.model_id,
                    "context_id": context_profile.context_id,
                    "batch_size": batch_size,
                    "error": build.metadata.get("error"),
                }
            ]
        )

    if model.family == "linear":
        matrix = build_linear_batch_matrix(
            model.weights, batch_size
        )
        expected = _linear_plain(model, X_batch)

        def operation():
            return encrypted_linear_batch(
                build.context,
                X_batch[:, : model.feature_count],
                model.weights,
                model.bias,
                matrix=matrix,
            )
    else:
        matrices = build_square_batch_matrices(
            model.fc1_weight,
            model.fc2_weight,
            batch_size,
        )
        expected = _square_plain(model, X_batch)

        def operation():
            return encrypted_square_batch(
                build.context,
                X_batch[:, : model.feature_count],
                model.fc1_weight,
                model.fc1_bias,
                model.fc2_weight,
                model.fc2_bias,
                matrices=matrices,
            )

    for _ in range(config.warmup_repeats):
        _, warm_result = operation()
        warm_result.decrypt()

    rows = []
    with PeakRSSMonitor() as monitor:
        for repeat in range(config.benchmark_repeats):
            started = time.perf_counter()
            encrypted, result = operation()
            encrypt_and_evaluate = time.perf_counter() - started

            decrypt_started = time.perf_counter()
            decrypted = np.asarray(
                result.decrypt()[:batch_size], dtype=np.float64
            )
            decrypt_seconds = time.perf_counter() - decrypt_started
            error = decrypted - expected
            rows.append(
                {
                    "success": True,
                    "model_id": model.model_id,
                    "context_id": context_profile.context_id,
                    "repeat": repeat,
                    "batch_size": batch_size,
                    "flat_input_slots": (
                        batch_size * model.feature_count
                    ),
                    "slot_capacity": context_profile.slot_count,
                    "encrypt_evaluate_seconds": encrypt_and_evaluate,
                    "decrypt_seconds": decrypt_seconds,
                    "total_seconds": (
                        encrypt_and_evaluate + decrypt_seconds
                    ),
                    "throughput_flows_per_second": (
                        batch_size
                        / max(
                            encrypt_and_evaluate + decrypt_seconds,
                            1e-15,
                        )
                    ),
                    "input_ciphertext_bytes": len(
                        encrypted.serialize()
                    ),
                    "output_ciphertext_bytes": len(
                        result.serialize()
                    ),
                    "input_bytes_per_flow": (
                        len(encrypted.serialize()) / batch_size
                    ),
                    "output_bytes_per_flow": (
                        len(result.serialize()) / batch_size
                    ),
                    "logit_mae": float(
                        np.mean(np.abs(error))
                    ),
                    "logit_rmse": float(
                        np.sqrt(np.mean(error ** 2))
                    ),
                    "logit_max_abs_error": float(
                        np.max(np.abs(error))
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame["peak_rss_delta_bytes_combination"] = (
        monitor.peak_delta_bytes
    )
    return frame


def run_packing_stage(
    config: Phase2BConfig,
    checkpoints: CheckpointManager,
    logger,
    family: str,
) -> dict[str, Any]:
    is_linear = family == "linear"
    output = config.output_root / (
        "04_linear_packing" if is_linear else "06_square_packing"
    )
    output.mkdir(parents=True, exist_ok=True)

    data = load_phase1_data(config.phase1_root)
    models = [data.L24, data.L32] if is_linear else [data.S16]
    contexts = (
        config.linear_contexts if is_linear else config.square_contexts
    )
    batch_sizes = (
        config.linear_batch_sizes
        if is_linear
        else config.square_batch_sizes
    )

    rng = np.random.default_rng(config.seed + (10 if is_linear else 20))
    generated = []
    for model in models:
        for context_profile in contexts:
            for batch_size in batch_sizes:
                flat_slots = batch_size * model.feature_count
                if flat_slots > context_profile.slot_count:
                    logger.info(
                        "Skipping %s/%s batch %d: %d slots > %d",
                        model.model_id,
                        context_profile.context_id,
                        batch_size,
                        flat_slots,
                        context_profile.slot_count,
                    )
                    continue

                name = (
                    f"{family}_packing__{model.model_id}"
                    f"__{context_profile.context_id}__b{batch_size}"
                )
                result_path = output / (
                    f"{model.model_id}__{context_profile.context_id}"
                    f"__batch{batch_size}.csv"
                )
                signature = {
                    **config.as_dict(),
                    "model_id": model.model_id,
                    "context": context_profile.as_dict(),
                    "batch_size": batch_size,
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
                    indices = rng.choice(
                        len(data.X_test),
                        size=batch_size,
                        replace=False,
                    )
                    frame = _benchmark_combination(
                        config,
                        model,
                        context_profile,
                        data.X_test[indices],
                        batch_size,
                        logger,
                    )
                    frame.to_csv(result_path, index=False)
                    checkpoints.mark(
                        name,
                        signature,
                        [result_path],
                    )
                generated.append(result_path)

    combined = pd.concat(
        [pd.read_csv(path) for path in generated],
        ignore_index=True,
    )
    combined_path = output / f"{family}_packing_all.csv"
    combined.to_csv(combined_path, index=False)
    return {
        "status": "completed",
        "combined": str(combined_path),
        "combinations": len(generated),
    }
