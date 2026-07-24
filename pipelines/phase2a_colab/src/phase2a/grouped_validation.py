from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .checkpoints import CheckpointManager
from .config import Phase2AConfig
from .data_pipeline import create_grouped_split, prepare_data
from .io_utils import atomic_json_dump, sha256_file
from .linear_eval import train_and_evaluate_linear


def run_grouped_validation(
    config: Phase2AConfig,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output_root = config.output_root / "02_grouped_split_validation"
    output_root.mkdir(parents=True, exist_ok=True)

    cleaned_path = (
        config.phase1_root / "shared" / "cleaned_dataset.parquet"
    )
    original_frame = pd.read_parquet(cleaned_path)
    base_signature = {
        **config.as_dict(),
        "cleaned_sha256": sha256_file(cleaned_path),
    }

    result_frames = []
    rankings = []

    for seed in config.split_seeds:
        name = f"grouped_validation_seed_{seed}"
        seed_dir = output_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / "linear_results.csv"
        ranking_path = seed_dir / "feature_ranking.csv"
        split_path = seed_dir / "split_assignments.csv.gz"
        metadata_path = seed_dir / "metadata.json"
        required = [
            result_path,
            ranking_path,
            split_path,
            metadata_path,
        ]
        signature = {**base_signature, "split_seed": seed}

        if checkpoints.valid(name, signature, required):
            logger.info(
                "Grouped split seed %s checkpoint valid; skipping.", seed
            )
        else:
            logger.info(
                "Grouped split seed %s preprocessing started.", seed
            )
            frame = original_frame.copy()
            frame["split"] = create_grouped_split(frame, seed)
            frame[
                [
                    "source_file",
                    "source_group",
                    "source_row",
                    "pseudo_group",
                    "attack_family",
                    "target_binary",
                    "split",
                ]
            ].to_csv(
                split_path,
                index=False,
                compression="gzip",
            )

            prepared = prepare_data(frame, config)
            logger.info(
                "Grouped split seed %s linear training started.", seed
            )
            results, metadata = train_and_evaluate_linear(
                prepared,
                config,
                context={"split_seed": seed},
            )
            results.to_csv(result_path, index=False)
            ranking = prepared.ranking.copy()
            ranking["split_seed"] = seed
            ranking.to_csv(ranking_path, index=False)
            atomic_json_dump(
                {
                    "split_seed": seed,
                    "preprocessing": prepared.metadata,
                    **metadata,
                },
                metadata_path,
            )
            checkpoints.mark(
                name,
                signature,
                required,
                metadata={
                    "rows": len(results),
                    "selected_features": prepared.selected_features,
                },
            )
            logger.info(
                "Grouped split seed %s completed.", seed
            )

        result_frames.append(pd.read_csv(result_path))
        ranking = pd.read_csv(ranking_path)
        if "split_seed" not in ranking.columns:
            ranking["split_seed"] = seed
        rankings.append(ranking)

    all_results = pd.concat(result_frames, ignore_index=True)
    all_rankings = pd.concat(rankings, ignore_index=True)
    results_path = output_root / "grouped_validation_all.csv"
    rankings_path = output_root / "feature_rankings_all.csv"
    all_results.to_csv(results_path, index=False)
    all_rankings.to_csv(rankings_path, index=False)

    return {
        "results": str(results_path),
        "rankings": str(rankings_path),
        "split_seeds": list(config.split_seeds),
    }
