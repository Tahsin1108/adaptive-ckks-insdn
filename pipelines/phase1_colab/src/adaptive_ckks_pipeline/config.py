from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PipelineConfig:
    data_root: Path
    project_root: Path
    seed: int = 42
    seeds: tuple[int, ...] = (42, 52, 62, 72, 82)
    split_block_size: int = 512
    selected_feature_counts: tuple[int, ...] = (8, 12, 16, 24, 32)
    default_feature_count: int = 16
    max_missing_fraction: float = 0.50
    min_numeric_parse_fraction: float = 0.95
    near_constant_variance: float = 1e-12
    correlation_threshold: float = 0.995
    mi_sample_size: int = 100_000
    figure_dpi: int = 1200
    max_epochs: int = 40
    patience: int = 7
    train_batch_size: int = 2048
    inference_batch_size: int = 8192
    hidden_widths: tuple[int, ...] = (8, 16)
    learning_rates: tuple[float, ...] = (1e-3, 5e-4)
    weight_decay: float = 1e-4
    target_fpr: float = 0.02
    run_ckks_smoke_test: bool = False

    def as_serializable_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["data_root"] = str(self.data_root)
        data["project_root"] = str(self.project_root)
        return data
