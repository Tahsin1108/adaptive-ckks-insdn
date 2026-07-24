from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import Phase2BConfig
from .fidelity import summarize_fidelity
from .io_utils import atomic_json_dump


def _ci(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(np.mean(values)) if n else float("nan")
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    half = (
        float(stats.t.ppf(0.975, n - 1) * std / math.sqrt(n))
        if n > 1 else 0.0
    )
    return mean, std, mean - half, mean + half


def _packing_summary(frame):
    expected_columns = [
        "model_id",
        "context_id",
        "batch_size",
        "repeats",
        "mean_logit_mae",
        "max_logit_max_abs_error",
        "mean_input_ciphertext_bytes",
        "mean_output_ciphertext_bytes",
        "mean_input_bytes_per_flow",
        "mean_output_bytes_per_flow",
        "peak_rss_delta_bytes",
        "total_seconds_mean",
        "total_seconds_std",
        "total_seconds_ci95_low",
        "total_seconds_ci95_high",
        "throughput_flows_per_second_mean",
        "throughput_flows_per_second_std",
        "throughput_flows_per_second_ci95_low",
        "throughput_flows_per_second_ci95_high",
        "encrypt_evaluate_seconds_mean",
        "encrypt_evaluate_seconds_std",
        "encrypt_evaluate_seconds_ci95_low",
        "encrypt_evaluate_seconds_ci95_high",
        "decrypt_seconds_mean",
        "decrypt_seconds_std",
        "decrypt_seconds_ci95_low",
        "decrypt_seconds_ci95_high",
    ]
    rows = []
    success = frame[frame["success"].eq(True)].copy()
    for keys, group in success.groupby(
        ["model_id", "context_id", "batch_size"]
    ):
        model_id, context_id, batch_size = keys
        row = {
            "model_id": model_id,
            "context_id": context_id,
            "batch_size": batch_size,
            "repeats": len(group),
            "mean_logit_mae": float(group["logit_mae"].mean()),
            "max_logit_max_abs_error": float(
                group["logit_max_abs_error"].max()
            ),
            "mean_input_ciphertext_bytes": float(
                group["input_ciphertext_bytes"].mean()
            ),
            "mean_output_ciphertext_bytes": float(
                group["output_ciphertext_bytes"].mean()
            ),
            "mean_input_bytes_per_flow": float(
                group["input_bytes_per_flow"].mean()
            ),
            "mean_output_bytes_per_flow": float(
                group["output_bytes_per_flow"].mean()
            ),
            "peak_rss_delta_bytes": int(
                group["peak_rss_delta_bytes_combination"].max()
            ),
        }
        for column in (
            "total_seconds",
            "throughput_flows_per_second",
            "encrypt_evaluate_seconds",
            "decrypt_seconds",
        ):
            mean, std, low, high = _ci(group[column])
            row[f"{column}_mean"] = mean
            row[f"{column}_std"] = std
            row[f"{column}_ci95_low"] = low
            row[f"{column}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows, columns=expected_columns)


def _plot_lines(
    frame,
    model_id,
    y,
    ylabel,
    title,
    path,
    dpi,
):
    subset = frame[frame["model_id"].eq(model_id)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for context_id, group in subset.groupby("context_id"):
        group = group.sort_values("batch_size")
        ax.plot(
            group["batch_size"],
            group[y],
            marker="o",
            label=context_id,
        )
    ax.set_xlabel("Packed flows per ciphertext")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_report(config: Phase2BConfig) -> dict[str, Any]:
    tables = config.output_root / "tables"
    figures = config.output_root / "figures"
    statistics = config.output_root / "07_statistics"
    final_profiles = config.output_root / "final_profiles"
    for directory in (tables, figures, statistics, final_profiles):
        directory.mkdir(parents=True, exist_ok=True)

    contexts = pd.read_csv(
        config.output_root
        / "02_context_validation"
        / "context_validation.csv"
    )
    linear_fidelity_raw = pd.read_csv(
        config.output_root
        / "03_linear_fidelity"
        / "linear_fidelity_all.csv"
    )
    square_fidelity_raw = pd.read_csv(
        config.output_root
        / "05_square_fidelity"
        / "square_fidelity_all.csv"
    )
    linear_packing_raw = pd.read_csv(
        config.output_root
        / "04_linear_packing"
        / "linear_packing_all.csv"
    )
    square_packing_raw = pd.read_csv(
        config.output_root
        / "06_square_packing"
        / "square_packing_all.csv"
    )

    linear_fidelity = summarize_fidelity(linear_fidelity_raw)
    square_fidelity = summarize_fidelity(square_fidelity_raw)
    linear_packing = _packing_summary(linear_packing_raw)
    square_packing = _packing_summary(square_packing_raw)

    contexts.to_csv(tables / "context_validation.csv", index=False)
    linear_fidelity.to_csv(
        tables / "linear_fidelity_summary.csv", index=False
    )
    square_fidelity.to_csv(
        tables / "square_fidelity_summary.csv", index=False
    )
    linear_packing.to_csv(
        tables / "linear_packing_summary.csv", index=False
    )
    square_packing.to_csv(
        tables / "square_packing_summary.csv", index=False
    )

    linear_candidates = []
    for _, row in linear_fidelity.iterrows():
        agreements = [
            value
            for key, value in row.items()
            if str(key).startswith("agreement__")
            and pd.notna(value)
        ]
        minimum_agreement = min(agreements) if agreements else 0.0
        linear_candidates.append(
            {
                "model_id": row["model_id"],
                "context_id": row["context_id"],
                "minimum_prediction_agreement": minimum_agreement,
                "logit_mae": row["logit_mae"],
                "accepted": bool(
                    minimum_agreement >= config.linear_agreement_target
                    and row["logit_mae"]
                    <= config.linear_max_logit_mae
                ),
            }
        )
    linear_acceptance = pd.DataFrame(linear_candidates)
    linear_acceptance.to_csv(
        tables / "linear_context_acceptance.csv", index=False
    )

    square_candidates = []
    for _, row in square_fidelity.iterrows():
        agreement = row.get("agreement__max_macro_f1", 0.0)
        square_candidates.append(
            {
                "model_id": row["model_id"],
                "context_id": row["context_id"],
                "prediction_agreement": agreement,
                "logit_mae": row["logit_mae"],
                "accepted": bool(
                    agreement >= config.square_agreement_target
                    and row["logit_mae"]
                    <= config.square_max_logit_mae
                ),
            }
        )
    square_acceptance = pd.DataFrame(square_candidates)
    square_acceptance.to_csv(
        tables / "square_context_acceptance.csv", index=False
    )

    def choose_best(model_id, acceptance, packing):
        if (
            acceptance.empty
            or packing.empty
            or "model_id" not in acceptance.columns
            or "model_id" not in packing.columns
        ):
            return None
        accepted = acceptance[
            acceptance["model_id"].eq(model_id)
            & acceptance["accepted"].eq(True)
        ]
        if accepted.empty:
            return None
        candidates = packing[
            packing["model_id"].eq(model_id)
            & packing["context_id"].isin(
                accepted["context_id"]
            )
        ]
        if candidates.empty:
            return None
        target_batch = (
            32 if model_id in {"L24", "L32"} else 4
        )
        candidates = candidates.assign(
            batch_distance=(
                candidates["batch_size"] - target_batch
            ).abs()
        ).sort_values(
            [
                "batch_distance",
                "total_seconds_mean",
                "mean_logit_mae",
            ]
        )
        return candidates.iloc[0].to_dict()

    best_l24 = choose_best(
        "L24", linear_acceptance, linear_packing
    )
    best_l32 = choose_best(
        "L32", linear_acceptance, linear_packing
    )
    best_s16 = choose_best(
        "S16", square_acceptance, square_packing
    )

    selections = {
        "L24": best_l24,
        "L32": best_l32,
        "S16": best_s16,
        "note": (
            "S16 remains an experimental feasibility baseline because "
            "its plaintext classification performance was below L24/L32."
        ),
    }
    atomic_json_dump(
        selections,
        final_profiles / "selected_ckks_profiles.json",
    )

    for model_id in ("L24", "L32"):
        _plot_lines(
            linear_packing,
            model_id,
            "total_seconds_mean",
            "Mean total seconds",
            f"{model_id}: Packed CKKS latency",
            figures / f"{model_id}_latency_vs_batch.png",
            config.figure_dpi,
        )
        _plot_lines(
            linear_packing,
            model_id,
            "throughput_flows_per_second_mean",
            "Flows per second",
            f"{model_id}: Packed CKKS throughput",
            figures / f"{model_id}_throughput_vs_batch.png",
            config.figure_dpi,
        )
        _plot_lines(
            linear_packing,
            model_id,
            "mean_input_bytes_per_flow",
            "Input ciphertext bytes per flow",
            f"{model_id}: Communication amortization",
            figures / f"{model_id}_bytes_per_flow.png",
            config.figure_dpi,
        )

    if not square_packing.empty:
        _plot_lines(
            square_packing,
            "S16",
            "total_seconds_mean",
            "Mean total seconds",
            "S16 square MLP: Packed CKKS latency",
            figures / "S16_latency_vs_batch.png",
            config.figure_dpi,
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    plot = linear_fidelity.copy()
    labels = (
        plot["model_id"].astype(str)
        + "\n"
        + plot["context_id"].astype(str)
    )
    ax.bar(labels, plot["logit_mae"])
    ax.set_yscale("log")
    ax.set_ylabel("Logit MAE (log scale)")
    ax.set_title("Linear CKKS plaintext-versus-encrypted error")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figures / "linear_fidelity_logit_mae.png",
        dpi=config.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    linear_ready = best_l24 is not None and best_l32 is not None
    square_ready = best_s16 is not None
    if linear_ready and square_ready:
        status = "READY_FOR_PHASE2C"
    elif linear_ready:
        status = "READY_FOR_PHASE2C_LINEAR_ONLY"
    else:
        status = "CHECK_REQUIRED"

    gate = {
        "status": status,
        "preset": config.preset,
        "linear_profiles_ready": linear_ready,
        "square_feasibility_profile_ready": square_ready,
        "selected_profiles": selections,
        "acceptance_targets": {
            "linear_prediction_agreement": (
                config.linear_agreement_target
            ),
            "square_prediction_agreement": (
                config.square_agreement_target
            ),
            "linear_max_logit_mae": (
                config.linear_max_logit_mae
            ),
            "square_max_logit_mae": (
                config.square_max_logit_mae
            ),
        },
        "next_phase": [
            "Implement the load- and threat-aware adaptive controller.",
            "Use the selected fixed CKKS contexts as immutable profiles.",
            "Compare static and adaptive profile policies.",
            "Retain S16 only if its utility and encrypted overhead justify escalation.",
        ],
    }
    atomic_json_dump(gate, config.output_root / "phase2b_gate.json")
    return gate
