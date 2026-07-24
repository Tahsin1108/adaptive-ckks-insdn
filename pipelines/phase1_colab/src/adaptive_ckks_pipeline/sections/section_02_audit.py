from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.data_utils import (
    discover_insdn_csvs,
    find_label_column,
    make_unique,
    normalize_attack_label,
    normalize_column_name,
)
from ..utils.io_utils import atomic_json_dump, sha256_file


SECTION = "section_02_audit"


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    cleaned_path = paths.shared / "cleaned_dataset.parquet"
    audit_path = paths.audit / "dataset_audit.json"
    hashes_path = paths.audit / "raw_file_sha256.json"
    family_counts_path = paths.audit / "attack_family_counts.csv"

    file_map = discover_insdn_csvs(config.data_root)
    raw_hashes = {
        key: sha256_file(path) for key, path in file_map.items()
    }
    payload = {
        **config.as_serializable_dict(),
        "raw_hashes": raw_hashes,
    }

    required = [
        cleaned_path,
        audit_path,
        hashes_path,
        family_counts_path,
    ]
    if checkpoints.is_valid(SECTION, payload, required):
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {
            "status": "skipped",
            "cleaned_dataset": str(cleaned_path),
        }

    frames = []
    per_file = []
    for source_key, path in file_map.items():
        logger.info("Loading %s", path)
        started = time.perf_counter()
        frame = pd.read_csv(path, low_memory=False)
        original_columns = list(frame.columns)
        frame.columns = make_unique(
            [normalize_column_name(column) for column in frame.columns]
        )
        label_column = find_label_column(frame.columns)
        if label_column is None:
            if source_key == "normal":
                frame["Label"] = "Normal"
                label_column = "Label"
            else:
                raise ValueError(
                    f"No label column was detected in {path.name}"
                )

        frame["attack_family"] = [
            normalize_attack_label(value, source_key)
            for value in frame[label_column].tolist()
        ]
        frame["target_binary"] = (
            frame["attack_family"] != "Normal"
        ).astype(np.int8)
        frame["source_file"] = path.name
        frame["source_group"] = source_key
        frame["source_row"] = np.arange(len(frame), dtype=np.int64)
        frame["pseudo_group"] = (
            frame["source_group"].astype(str)
            + "_"
            + (
                frame["source_row"] // config.split_block_size
            ).astype(str)
        )
        frames.append(frame)
        per_file.append({
            "source_key": source_key,
            "path": str(path),
            "sha256": raw_hashes[source_key],
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "detected_label_column": label_column,
            "load_seconds": time.perf_counter() - started,
            "original_columns": original_columns,
            "normalized_columns": list(frame.columns),
            "attack_family_counts": (
                frame["attack_family"]
                .value_counts(dropna=False)
                .to_dict()
            ),
        })

    combined = pd.concat(frames, ignore_index=True, sort=False)
    before = len(combined)
    duplicate_subset = [
        column for column in combined.columns
        if column not in {
            "source_file",
            "source_group",
            "source_row",
            "pseudo_group",
        }
    ]
    duplicate_mask = combined.duplicated(
        subset=duplicate_subset,
        keep="first",
    )
    combined = combined.loc[~duplicate_mask].reset_index(drop=True)
    combined.to_parquet(cleaned_path, index=False)

    audit = {
        "raw_rows": int(before),
        "rows_after_exact_deduplication": int(len(combined)),
        "exact_duplicates_removed": int(duplicate_mask.sum()),
        "columns_after_union": int(len(combined.columns)),
        "binary_distribution": (
            combined["target_binary"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "attack_family_distribution": (
            combined["attack_family"]
            .value_counts()
            .to_dict()
        ),
        "source_distribution": (
            combined["source_group"]
            .value_counts()
            .to_dict()
        ),
        "pseudo_groups": int(combined["pseudo_group"].nunique()),
        "per_file": per_file,
    }
    atomic_json_dump(audit, audit_path)
    atomic_json_dump(raw_hashes, hashes_path)
    combined["attack_family"].value_counts().rename_axis(
        "attack_family"
    ).reset_index(name="count").to_csv(
        family_counts_path,
        index=False,
    )

    checkpoints.mark_done(
        SECTION,
        payload,
        required,
        metadata={
            "rows": len(combined),
            "duplicates_removed": int(duplicate_mask.sum()),
        },
    )
    return {
        "status": "completed",
        "rows": len(combined),
        "cleaned_dataset": str(cleaned_path),
    }
