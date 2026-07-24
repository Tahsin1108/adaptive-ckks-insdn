from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.io_utils import sha256_file
from ..utils.data_utils import (
    IDENTIFIER_PATTERNS,
    is_identifier_column,
    numeric_frame,
)


SECTION = "section_03_preprocessing"

METADATA_COLUMNS = {
    "attack_family",
    "target_binary",
    "source_file",
    "source_group",
    "source_row",
    "pseudo_group",
    "split",
}


def _create_split(frame: pd.DataFrame, config: PipelineConfig) -> pd.Series:
    y = frame["target_binary"].to_numpy()
    groups = frame["pseudo_group"].astype(str).to_numpy()
    dummy = np.zeros((len(frame), 1), dtype=np.uint8)

    outer = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=config.seed,
    )
    train_val_index, test_index = next(
        outer.split(dummy, y, groups)
    )

    inner_dummy = np.zeros((len(train_val_index), 1), dtype=np.uint8)
    inner = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=config.seed + 1,
    )
    inner_train_relative, validation_relative = next(
        inner.split(
            inner_dummy,
            y[train_val_index],
            groups[train_val_index],
        )
    )

    split = np.full(len(frame), "unused", dtype=object)
    split[test_index] = "test"
    split[train_val_index[validation_relative]] = "val"
    split[train_val_index[inner_train_relative]] = "train"
    if np.any(split == "unused"):
        raise RuntimeError("Some rows were not assigned to a split.")
    return pd.Series(split, index=frame.index, name="split")


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    cleaned_path = paths.shared / "cleaned_dataset.parquet"
    split_path = paths.preprocessing / "split_assignments.csv.gz"
    arrays_path = paths.shared / "processed_arrays.npz"
    preprocessor_path = paths.preprocessing / "preprocessor.joblib"
    ranking_path = paths.preprocessing / "feature_ranking.csv"
    parse_report_path = paths.preprocessing / "numeric_parse_report.csv"
    binary_dist_path = paths.preprocessing / "binary_split_distribution.csv"
    family_dist_path = paths.preprocessing / "family_split_distribution.csv"

    payload = {
        **config.as_serializable_dict(),
        "cleaned_dataset_sha256": sha256_file(cleaned_path),
    }
    required = [
        split_path,
        arrays_path,
        preprocessor_path,
        ranking_path,
        parse_report_path,
        binary_dist_path,
        family_dist_path,
    ]
    if checkpoints.is_valid(SECTION, payload, required):
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {"status": "skipped", "arrays": str(arrays_path)}

    frame = pd.read_parquet(cleaned_path)
    frame["split"] = _create_split(frame, config)

    split_frame = frame[
        [
            "source_file",
            "source_group",
            "source_row",
            "pseudo_group",
            "attack_family",
            "target_binary",
            "split",
        ]
    ].copy()
    split_frame.to_csv(
        split_path,
        index=False,
        compression="gzip",
    )

    group_sets = {
        split: set(
            frame.loc[
                frame["split"].eq(split),
                "pseudo_group",
            ].astype(str)
        )
        for split in ("train", "val", "test")
    }
    assert group_sets["train"].isdisjoint(group_sets["val"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["val"].isdisjoint(group_sets["test"])

    (
        frame.groupby(["split", "target_binary"])
        .size()
        .rename("count")
        .reset_index()
        .to_csv(binary_dist_path, index=False)
    )
    (
        frame.groupby(["split", "attack_family"])
        .size()
        .rename("count")
        .reset_index()
        .to_csv(family_dist_path, index=False)
    )

    candidates = [
        column for column in frame.columns
        if column not in METADATA_COLUMNS
        and not is_identifier_column(column)
    ]

    train_mask = frame["split"].eq("train")
    val_mask = frame["split"].eq("val")
    test_mask = frame["split"].eq("test")

    numeric_columns = []
    parse_rows = []
    for column in candidates:
        converted = pd.to_numeric(
            frame.loc[train_mask, column],
            errors="coerce",
        )
        parse_fraction = float(converted.notna().mean())
        missing_fraction = float(converted.isna().mean())
        parse_rows.append({
            "feature": column,
            "numeric_parse_fraction": parse_fraction,
            "missing_fraction_after_numeric_coercion": missing_fraction,
        })
        if (
            parse_fraction >= config.min_numeric_parse_fraction
            and missing_fraction <= config.max_missing_fraction
        ):
            numeric_columns.append(column)
    pd.DataFrame(parse_rows).to_csv(
        parse_report_path,
        index=False,
    )

    if not numeric_columns:
        raise RuntimeError("No numeric columns passed the audit.")

    train_frame = numeric_frame(frame, train_mask, numeric_columns)
    val_frame = numeric_frame(frame, val_mask, numeric_columns)
    test_frame = numeric_frame(frame, test_mask, numeric_columns)

    y_train = frame.loc[train_mask, "target_binary"].to_numpy(np.int8)
    y_val = frame.loc[val_mask, "target_binary"].to_numpy(np.int8)
    y_test = frame.loc[test_mask, "target_binary"].to_numpy(np.int8)
    family_train = (
        frame.loc[train_mask, "attack_family"].astype(str).to_numpy()
    )
    family_val = (
        frame.loc[val_mask, "attack_family"].astype(str).to_numpy()
    )
    family_test = (
        frame.loc[test_mask, "attack_family"].astype(str).to_numpy()
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train_frame)
    X_val = imputer.transform(val_frame)
    X_test = imputer.transform(test_frame)

    variances = np.nanvar(X_train, axis=0)
    variance_keep_mask = variances > config.near_constant_variance
    variance_columns = np.array(numeric_columns)[
        variance_keep_mask
    ].tolist()

    X_train = X_train[:, variance_keep_mask]
    X_val = X_val[:, variance_keep_mask]
    X_test = X_test[:, variance_keep_mask]

    rng = np.random.default_rng(config.seed)
    sample_size = min(len(X_train), config.mi_sample_size)
    sample_index = rng.choice(
        len(X_train),
        size=sample_size,
        replace=False,
    )

    correlation_frame = pd.DataFrame(
        X_train[sample_index],
        columns=variance_columns,
    )
    correlation = correlation_frame.corr().abs()
    upper = correlation.where(
        np.triu(np.ones(correlation.shape), k=1).astype(bool)
    )
    correlation_dropped = [
        column for column in upper.columns
        if (upper[column] > config.correlation_threshold).any()
    ]
    correlation_keep_mask = np.array(
        [
            column not in set(correlation_dropped)
            for column in variance_columns
        ]
    )
    correlation_columns = np.array(variance_columns)[
        correlation_keep_mask
    ].tolist()

    X_train = X_train[:, correlation_keep_mask]
    X_val = X_val[:, correlation_keep_mask]
    X_test = X_test[:, correlation_keep_mask]

    scaler = MinMaxScaler(feature_range=(-1.0, 1.0), clip=True)
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    mutual_information = mutual_info_classif(
        X_train[sample_index],
        y_train[sample_index],
        random_state=config.seed,
        n_neighbors=3,
    )
    ranking = pd.DataFrame({
        "feature": correlation_columns,
        "mutual_information": mutual_information,
    }).sort_values(
        ["mutual_information", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    ranking.to_csv(ranking_path, index=False)

    max_features = min(
        max(config.selected_feature_counts),
        len(ranking),
    )
    selected_names = ranking.head(max_features)["feature"].tolist()
    selected_indices = [
        correlation_columns.index(name)
        for name in selected_names
    ]

    X_train = X_train[:, selected_indices].astype(np.float32)
    X_val = X_val[:, selected_indices].astype(np.float32)
    X_test = X_test[:, selected_indices].astype(np.float32)

    np.savez_compressed(
        arrays_path,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        family_train=family_train,
        family_val=family_val,
        family_test=family_test,
        selected_feature_names=np.array(
            selected_names,
            dtype=object,
        ),
    )
    joblib.dump(
        {
            "identifier_patterns": IDENTIFIER_PATTERNS,
            "numeric_columns": numeric_columns,
            "imputer": imputer,
            "variance_keep_mask": variance_keep_mask,
            "variance_columns": variance_columns,
            "correlation_threshold": config.correlation_threshold,
            "correlation_dropped": correlation_dropped,
            "correlation_keep_mask": correlation_keep_mask,
            "correlation_columns": correlation_columns,
            "scaler": scaler,
            "feature_ranking": ranking,
            "selected_feature_names": selected_names,
        },
        preprocessor_path,
    )

    checkpoints.mark_done(
        SECTION,
        payload,
        required,
        metadata={
            "train_shape": X_train.shape,
            "val_shape": X_val.shape,
            "test_shape": X_test.shape,
            "selected_feature_count": len(selected_names),
        },
    )
    return {
        "status": "completed",
        "arrays": str(arrays_path),
        "selected_feature_count": len(selected_names),
    }
