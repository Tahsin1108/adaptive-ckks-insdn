from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler

from .config import Phase2AConfig


METADATA_COLUMNS = {
    "attack_family",
    "target_binary",
    "source_file",
    "source_group",
    "source_row",
    "pseudo_group",
    "split",
}

IDENTIFIER_PATTERNS = [
    r"(^|_)flow_?id($|_)",
    r"(^|_)(src|source)_?ip($|_)",
    r"(^|_)(dst|dest|destination)_?ip($|_)",
    r"(^|_)timestamp($|_)",
    r"(^|_)time_?stamp($|_)",
]

PORT_VARIANTS = {
    "original": set(),
    "no_src_port": {"Src_Port"},
    "no_dst_port": {"Dst_Port"},
    "no_ports": {"Src_Port", "Dst_Port"},
    "no_ports_protocol": {"Src_Port", "Dst_Port", "Protocol"},
}


@dataclass
class PreparedData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    family_test: np.ndarray
    selected_features: list[str]
    ranking: pd.DataFrame
    metadata: dict[str, Any]


def is_identifier_column(name: str) -> bool:
    low = name.lower()
    return any(re.search(pattern, low) for pattern in IDENTIFIER_PATTERNS)


def create_grouped_split(
    frame: pd.DataFrame,
    seed: int,
) -> pd.Series:
    y = frame["target_binary"].to_numpy()
    groups = frame["pseudo_group"].astype(str).to_numpy()
    dummy = np.zeros((len(frame), 1), dtype=np.uint8)

    outer = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    train_val_indices, test_indices = next(
        outer.split(dummy, y, groups)
    )

    inner = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=seed + 1000,
    )
    inner_dummy = np.zeros((len(train_val_indices), 1), dtype=np.uint8)
    train_relative, val_relative = next(
        inner.split(
            inner_dummy,
            y[train_val_indices],
            groups[train_val_indices],
        )
    )

    split = np.full(len(frame), "unused", dtype=object)
    split[test_indices] = "test"
    split[train_val_indices[val_relative]] = "val"
    split[train_val_indices[train_relative]] = "train"
    if np.any(split == "unused"):
        raise RuntimeError("Incomplete grouped split.")
    return pd.Series(split, index=frame.index, name="split")


def _numeric_frame(
    frame: pd.DataFrame,
    mask: pd.Series,
    columns: list[str],
) -> pd.DataFrame:
    return (
        frame.loc[mask, columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def prepare_data(
    frame: pd.DataFrame,
    config: Phase2AConfig,
    removed_features: set[str] | None = None,
) -> PreparedData:
    removed_features = removed_features or set()

    train_mask = frame["split"].eq("train")
    val_mask = frame["split"].eq("val")
    test_mask = frame["split"].eq("test")

    candidates = [
        column
        for column in frame.columns
        if column not in METADATA_COLUMNS
        and column not in removed_features
        and not is_identifier_column(column)
    ]

    numeric_columns = []
    for column in candidates:
        converted = pd.to_numeric(
            frame.loc[train_mask, column],
            errors="coerce",
        )
        if (
            float(converted.notna().mean())
            >= config.min_numeric_parse_fraction
            and float(converted.isna().mean())
            <= config.max_missing_fraction
        ):
            numeric_columns.append(column)

    if not numeric_columns:
        raise RuntimeError("No numeric features survived preprocessing.")

    train_frame = _numeric_frame(frame, train_mask, numeric_columns)
    val_frame = _numeric_frame(frame, val_mask, numeric_columns)
    test_frame = _numeric_frame(frame, test_mask, numeric_columns)

    y_train = frame.loc[train_mask, "target_binary"].to_numpy(np.int8)
    y_val = frame.loc[val_mask, "target_binary"].to_numpy(np.int8)
    y_test = frame.loc[test_mask, "target_binary"].to_numpy(np.int8)
    family_test = (
        frame.loc[test_mask, "attack_family"].astype(str).to_numpy()
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(train_frame)
    X_val = imputer.transform(val_frame)
    X_test = imputer.transform(test_frame)

    variances = np.nanvar(X_train, axis=0)
    variance_keep = variances > config.near_constant_variance
    variance_columns = np.array(numeric_columns)[variance_keep].tolist()
    X_train = X_train[:, variance_keep]
    X_val = X_val[:, variance_keep]
    X_test = X_test[:, variance_keep]

    rng = np.random.default_rng(42)
    sample_size = min(len(X_train), config.mi_sample_size)
    sample_indices = rng.choice(
        len(X_train), size=sample_size, replace=False
    )

    correlation_frame = pd.DataFrame(
        X_train[sample_indices],
        columns=variance_columns,
    )
    correlation = correlation_frame.corr().abs()
    upper = correlation.where(
        np.triu(np.ones(correlation.shape), k=1).astype(bool)
    )
    correlation_drop = [
        column
        for column in upper.columns
        if (upper[column] > config.correlation_threshold).any()
    ]
    correlation_keep = np.array(
        [
            column not in set(correlation_drop)
            for column in variance_columns
        ]
    )
    correlation_columns = np.array(variance_columns)[
        correlation_keep
    ].tolist()
    X_train = X_train[:, correlation_keep]
    X_val = X_val[:, correlation_keep]
    X_test = X_test[:, correlation_keep]

    scaler = MinMaxScaler(feature_range=(-1.0, 1.0), clip=True)
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    mutual_information = mutual_info_classif(
        X_train[sample_indices],
        y_train[sample_indices],
        random_state=42,
        n_neighbors=3,
    )
    ranking = pd.DataFrame(
        {
            "feature": correlation_columns,
            "mutual_information": mutual_information,
        }
    ).sort_values(
        ["mutual_information", "feature"],
        ascending=[False, True],
    ).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)

    max_count = min(max(config.feature_counts), len(ranking))
    selected_features = ranking.head(max_count)["feature"].tolist()
    indices = [
        correlation_columns.index(feature)
        for feature in selected_features
    ]

    X_train = X_train[:, indices].astype(np.float32)
    X_val = X_val[:, indices].astype(np.float32)
    X_test = X_test[:, indices].astype(np.float32)

    return PreparedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        family_test=family_test,
        selected_features=selected_features,
        ranking=ranking,
        metadata={
            "numeric_feature_count": len(numeric_columns),
            "variance_feature_count": len(variance_columns),
            "correlation_feature_count": len(correlation_columns),
            "correlation_dropped": correlation_drop,
            "removed_features": sorted(removed_features),
            "train_rows": int(train_mask.sum()),
            "val_rows": int(val_mask.sum()),
            "test_rows": int(test_mask.sum()),
        },
    )
