from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import Phase2AConfig
from .io_utils import atomic_json_dump


def _mean_ci(series: pd.Series) -> dict[str, float]:
    values = series.dropna().astype(float).to_numpy()
    n = len(values)
    mean = float(np.mean(values)) if n else float("nan")
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if n > 1:
        half = float(
            stats.t.ppf(0.975, df=n - 1) * std / math.sqrt(n)
        )
    else:
        half = 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def _paired_wilcoxon(
    frame: pd.DataFrame,
    feature_a: int,
    feature_b: int,
    policy: str,
    metric: str,
) -> dict[str, Any]:
    subset = frame[
        frame["threshold_policy"].eq(policy)
    ]
    pivot = subset.pivot_table(
        index="split_seed",
        columns="feature_count",
        values=metric,
        aggfunc="first",
    )
    if (
        feature_a not in pivot.columns
        or feature_b not in pivot.columns
    ):
        return {"available": False}
    paired = pivot[[feature_a, feature_b]].dropna()
    if len(paired) < 2:
        return {"available": False}
    differences = (
        paired[feature_a] - paired[feature_b]
    ).to_numpy()
    if np.allclose(differences, 0):
        statistic, p_value = 0.0, 1.0
    else:
        statistic, p_value = stats.wilcoxon(
            paired[feature_a],
            paired[feature_b],
            zero_method="wilcox",
            alternative="two-sided",
        )
    return {
        "available": True,
        "n": int(len(paired)),
        "feature_a": feature_a,
        "feature_b": feature_b,
        "policy": policy,
        "metric": metric,
        "mean_difference_a_minus_b": float(
            np.mean(differences)
        ),
        "median_difference_a_minus_b": float(
            np.median(differences)
        ),
        "wilcoxon_statistic": float(statistic),
        "p_value": float(p_value),
    }


def _save_bar(
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    ylabel: str,
    path: Path,
    dpi: int,
) -> None:
    plot_frame = frame.copy()
    labels = plot_frame[x].astype(str).tolist()
    values = plot_frame[y].astype(float).tolist()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_xlabel(x.replace("_", " ").title())
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_report(config: Phase2AConfig) -> dict[str, Any]:
    tables_dir = config.output_root / "tables"
    figures_dir = config.output_root / "figures"
    stats_dir = config.output_root / "03_statistics"
    for directory in (tables_dir, figures_dir, stats_dir):
        directory.mkdir(parents=True, exist_ok=True)

    port = pd.read_csv(
        config.output_root
        / "01_port_ablation"
        / "port_ablation_linear_all.csv"
    )
    grouped = pd.read_csv(
        config.output_root
        / "02_grouped_split_validation"
        / "grouped_validation_all.csv"
    )
    rankings = pd.read_csv(
        config.output_root
        / "02_grouped_split_validation"
        / "feature_rankings_all.csv"
    )

    port_summary = (
        port.groupby(
            ["variant", "feature_count", "threshold_policy"],
            as_index=False,
        )
        .agg(
            test_accuracy=("test_accuracy", "first"),
            test_macro_f1=("test_macro_f1", "first"),
            test_fpr=("test_fpr", "first"),
            test_fnr=("test_fnr", "first"),
            test_recall_attack=("test_recall_attack", "first"),
            test_pr_auc=("test_pr_auc", "first"),
            test_roc_auc=("test_roc_auc", "first"),
        )
    )
    port_summary.to_csv(
        tables_dir / "port_ablation_summary.csv",
        index=False,
    )

    metric_names = [
        "test_accuracy",
        "test_macro_f1",
        "test_fpr",
        "test_fnr",
        "test_recall_attack",
        "test_pr_auc",
        "test_roc_auc",
    ]
    summary_rows = []
    for keys, group in grouped.groupby(
        ["feature_count", "threshold_policy"]
    ):
        feature_count, policy = keys
        row = {
            "feature_count": feature_count,
            "threshold_policy": policy,
        }
        for metric in metric_names:
            statistics = _mean_ci(group[metric])
            for name, value in statistics.items():
                row[f"{metric}_{name}"] = value
        summary_rows.append(row)
    grouped_summary = pd.DataFrame(summary_rows)
    grouped_summary.to_csv(
        tables_dir / "grouped_validation_summary.csv",
        index=False,
    )

    max_rank = max(config.feature_counts)
    top_rankings = rankings[rankings["rank"] <= max_rank].copy()
    frequency_rows = []
    for feature, group in top_rankings.groupby("feature"):
        ranks = group["rank"].astype(float)
        frequency_rows.append(
            {
                "feature": feature,
                "selection_count_top32": int(len(group)),
                "selection_frequency_top32": float(
                    len(group) / len(config.split_seeds)
                ),
                "mean_rank": float(ranks.mean()),
                "std_rank": float(ranks.std(ddof=1))
                if len(ranks) > 1
                else 0.0,
                "top24_count": int((ranks <= 24).sum()),
                "top24_frequency": float(
                    (ranks <= 24).sum()
                    / len(config.split_seeds)
                ),
            }
        )
    feature_stability = pd.DataFrame(frequency_rows).sort_values(
        [
            "selection_frequency_top32",
            "top24_frequency",
            "mean_rank",
        ],
        ascending=[False, False, True],
    )
    feature_stability.to_csv(
        tables_dir / "feature_stability.csv",
        index=False,
    )

    seed_sets = {}
    for seed in config.split_seeds:
        seed_ranking = rankings[
            rankings["split_seed"].eq(seed)
        ].sort_values("rank")
        seed_sets[seed] = set(
            seed_ranking.head(max_rank)["feature"]
        )

    jaccard = pd.DataFrame(
        index=config.split_seeds,
        columns=config.split_seeds,
        dtype=float,
    )
    for seed_a in config.split_seeds:
        for seed_b in config.split_seeds:
            union = seed_sets[seed_a] | seed_sets[seed_b]
            intersection = seed_sets[seed_a] & seed_sets[seed_b]
            jaccard.loc[seed_a, seed_b] = (
                len(intersection) / max(len(union), 1)
            )
    jaccard.to_csv(tables_dir / "feature_jaccard_matrix.csv")

    tests = {}
    for policy in ("target_fpr_1pct", "target_fpr_2pct"):
        for metric in (
            "test_macro_f1",
            "test_fpr",
            "test_fnr",
            "test_recall_attack",
        ):
            key = f"{policy}_{metric}_24_vs_32"
            tests[key] = _paired_wilcoxon(
                grouped,
                24,
                32,
                policy,
                metric,
            )
    atomic_json_dump(
        tests,
        stats_dir / "paired_statistical_tests.json",
    )

    port_plot = port_summary[
        port_summary["threshold_policy"].eq(
            "target_fpr_2pct"
        )
        & port_summary["feature_count"].eq(24)
    ].copy()
    _save_bar(
        port_plot,
        "variant",
        "test_macro_f1",
        "Port Ablation: L24 at 2% Validation-FPR Policy",
        "Test Macro-F1",
        figures_dir / "port_ablation_l24_macro_f1.png",
        config.figure_dpi,
    )
    _save_bar(
        port_plot,
        "variant",
        "test_fpr",
        "Port Ablation: L24 Test FPR",
        "Test FPR",
        figures_dir / "port_ablation_l24_fpr.png",
        config.figure_dpi,
    )

    frequency_plot = feature_stability.head(20).copy()
    _save_bar(
        frequency_plot,
        "feature",
        "selection_frequency_top32",
        "Top-32 Feature Selection Frequency Across Splits",
        "Selection Frequency",
        figures_dir / "feature_selection_frequency.png",
        config.figure_dpi,
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(jaccard.to_numpy(dtype=float))
    ax.set_xticks(
        range(len(config.split_seeds)),
        labels=[str(seed) for seed in config.split_seeds],
    )
    ax.set_yticks(
        range(len(config.split_seeds)),
        labels=[str(seed) for seed in config.split_seeds],
    )
    ax.set_xlabel("Split seed")
    ax.set_ylabel("Split seed")
    ax.set_title("Top-32 Feature-Set Jaccard Similarity")
    for i in range(len(config.split_seeds)):
        for j in range(len(config.split_seeds)):
            ax.text(
                j,
                i,
                f"{jaccard.iloc[i, j]:.2f}",
                ha="center",
                va="center",
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "feature_jaccard_heatmap.png",
        dpi=config.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)

    required_seed_count = len(config.split_seeds)
    completed_seed_count = grouped["split_seed"].nunique()
    completed_variants = port["variant"].nunique()

    gate = {
        "status": (
            "READY_FOR_PHASE2B"
            if completed_seed_count == required_seed_count
            and completed_variants == 5
            else "CHECK_REQUIRED"
        ),
        "port_ablation_variants_completed": int(
            completed_variants
        ),
        "grouped_split_seeds_completed": int(
            completed_seed_count
        ),
        "required_grouped_split_seeds": required_seed_count,
        "square_port_ablation_included": (
            config.include_square_ablation
        ),
        "key_outputs": {
            "port_ablation_summary": str(
                tables_dir / "port_ablation_summary.csv"
            ),
            "grouped_validation_summary": str(
                tables_dir / "grouped_validation_summary.csv"
            ),
            "feature_stability": str(
                tables_dir / "feature_stability.csv"
            ),
            "feature_jaccard_matrix": str(
                tables_dir / "feature_jaccard_matrix.csv"
            ),
            "statistical_tests": str(
                stats_dir / "paired_statistical_tests.json"
            ),
        },
        "next_phase": [
            "Freeze accepted feature profiles.",
            "Implement fixed CKKS-L24 inference.",
            "Implement fixed CKKS-L32 inference.",
            "Implement CKKS square-MLP inference.",
            "Benchmark scales, modulus chains, packing, latency, memory, and ciphertext size.",
            "Measure encrypted-versus-plaintext prediction fidelity.",
        ],
    }
    atomic_json_dump(
        gate, config.output_root / "phase2a_gate.json"
    )
    return gate
