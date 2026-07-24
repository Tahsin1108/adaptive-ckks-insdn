from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Phase2AConfig:
    phase1_root: Path
    output_root: Path
    split_seeds: tuple[int, ...] = (42, 52, 62, 72, 82)
    feature_counts: tuple[int, ...] = (24, 32)
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0)
    threshold_targets: tuple[float, ...] = (0.01, 0.02)
    include_square_ablation: bool = False
    square_variants: tuple[str, ...] = (
        "original",
        "no_ports",
        "no_ports_protocol",
    )
    square_seeds: tuple[int, ...] = (42, 52, 62)
    square_feature_count: int = 16
    square_hidden_width: int = 16
    square_learning_rate: float = 1e-3
    max_epochs: int = 35
    patience: int = 6
    train_batch_size: int = 2048
    inference_batch_size: int = 8192
    min_numeric_parse_fraction: float = 0.95
    max_missing_fraction: float = 0.50
    near_constant_variance: float = 1e-12
    correlation_threshold: float = 0.995
    mi_sample_size: int = 100000
    figure_dpi: int = 1200
    split_block_size: int = 512

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase1_root"] = str(self.phase1_root)
        data["output_root"] = str(self.output_root)
        return data
