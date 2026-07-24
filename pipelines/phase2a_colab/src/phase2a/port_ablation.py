from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .checkpoints import CheckpointManager
from .config import Phase2AConfig
from .data_pipeline import PORT_VARIANTS, prepare_data
from .io_utils import atomic_json_dump, sha256_file
from .linear_eval import train_and_evaluate_linear
from .square_eval import evaluate_square_ablation


def run_port_ablation(
    config: Phase2AConfig,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output_root = config.output_root / "01_port_ablation"
    output_root.mkdir(parents=True, exist_ok=True)

    cleaned_path = (
        config.phase1_root / "shared" / "cleaned_dataset.parquet"
    )
    split_path = (
        config.phase1_root
        / "03_preprocessing"
        / "split_assignments.csv.gz"
    )
    frame = pd.read_parquet(cleaned_path)
    split_frame = pd.read_csv(split_path)
    if len(frame) != len(split_frame):
        raise RuntimeError(
            "Phase 1 cleaned dataset and split assignment lengths differ."
        )
    frame["split"] = split_frame["split"].to_numpy()

    base_signature = {
        **config.as_dict(),
        "cleaned_sha256": sha256_file(cleaned_path),
        "split_sha256": sha256_file(split_path),
    }

    linear_outputs = []
    square_outputs = []

    for variant, removed in PORT_VARIANTS.items():
        name = f"port_ablation_{variant}"
        variant_dir = output_root / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        result_path = variant_dir / "linear_results.csv"
        ranking_path = variant_dir / "feature_ranking.csv"
        metadata_path = variant_dir / "metadata.json"
        required = [result_path, ranking_path, metadata_path]
        signature = {
            **base_signature,
            "variant": variant,
            "removed_features": sorted(removed),
        }

        if checkpoints.valid(name, signature, required):
            logger.info(
                "Port ablation %-18s checkpoint valid; skipping.",
                variant,
            )
        else:
            logger.info(
                "Port ablation %-18s preprocessing and training started.",
                variant,
            )
            prepared = prepare_data(
                frame=frame,
                config=config,
                removed_features=set(removed),
            )
            results, metadata = train_and_evaluate_linear(
                prepared,
                config,
                context={"variant": variant},
            )
            results.to_csv(result_path, index=False)
            prepared.ranking.to_csv(ranking_path, index=False)
            atomic_json_dump(
                {
                    "variant": variant,
                    "removed_features": sorted(removed),
                    "preprocessing": prepared.metadata,
                    **metadata,
                },
                metadata_path,
            )
            checkpoints.mark(
                name,
                signature,
                required,
                metadata={"rows": len(results)},
            )
            logger.info(
                "Port ablation %-18s completed.", variant
            )
        linear_outputs.append(pd.read_csv(result_path))

        if (
            config.include_square_ablation
            and variant in config.square_variants
        ):
            square_name = f"square_port_ablation_{variant}"
            square_path = variant_dir / "square_results.csv"
            square_signature = {
                **signature,
                "square_seeds": config.square_seeds,
                "square_feature_count": config.square_feature_count,
            }
            if checkpoints.valid(
                square_name, square_signature, [square_path]
            ):
                logger.info(
                    "Square ablation %-16s checkpoint valid; skipping.",
                    variant,
                )
            else:
                logger.info(
                    "Square ablation %-16s training started.",
                    variant,
                )
                prepared = prepare_data(
                    frame=frame,
                    config=config,
                    removed_features=set(removed),
                )
                square_results = evaluate_square_ablation(
                    prepared,
                    config,
                    context={"variant": variant},
                )
                square_results.to_csv(square_path, index=False)
                checkpoints.mark(
                    square_name,
                    square_signature,
                    [square_path],
                    metadata={"rows": len(square_results)},
                )
                logger.info(
                    "Square ablation %-16s completed.", variant
                )
            square_outputs.append(pd.read_csv(square_path))

    combined_linear = pd.concat(
        linear_outputs, ignore_index=True
    )
    combined_path = output_root / "port_ablation_linear_all.csv"
    combined_linear.to_csv(combined_path, index=False)

    if square_outputs:
        pd.concat(square_outputs, ignore_index=True).to_csv(
            output_root / "port_ablation_square_all.csv",
            index=False,
        )

    return {
        "linear_results": str(combined_path),
        "variants": list(PORT_VARIANTS),
        "square_ablation_included": config.include_square_ablation,
    }
