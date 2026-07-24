from __future__ import annotations

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import scipy

from .checkpoints import CheckpointManager
from .config import Phase2AConfig
from .grouped_validation import run_grouped_validation
from .io_utils import atomic_json_dump, sha256_file
from .port_ablation import run_port_ablation
from .report import build_report


class Phase2ARunner:
    def __init__(
        self,
        config: Phase2AConfig,
        force_section: str | None = None,
        stop_after: str | None = None,
    ):
        self.config = config
        self.force_section = force_section
        self.stop_after = stop_after
        self._create_directories()
        self.checkpoints = CheckpointManager(
            config.output_root / "checkpoints"
        )
        self.logger = self._logger()

    def _create_directories(self) -> None:
        for relative in (
            "checkpoints",
            "logs",
            "manifests",
            "01_port_ablation",
            "02_grouped_split_validation",
            "03_statistics",
            "figures",
            "tables",
        ):
            (self.config.output_root / relative).mkdir(
                parents=True, exist_ok=True
            )

    def _logger(self):
        logger = logging.getLogger("phase2a")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)
        file_handler = logging.FileHandler(
            self.config.output_root / "logs" / "phase2a.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def _validate_inputs(self) -> None:
        required = [
            self.config.phase1_root
            / "shared"
            / "cleaned_dataset.parquet",
            self.config.phase1_root
            / "03_preprocessing"
            / "split_assignments.csv.gz",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Required Phase 1 artifacts are missing:\n"
                + "\n".join(missing)
            )

    def run(self) -> dict[str, Any]:
        self._validate_inputs()
        if self.force_section:
            self.checkpoints.invalidate_prefix(
                self.force_section
            )

        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "config": self.config.as_dict(),
        }
        try:
            import torch
            environment.update(
                {
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device": (
                        torch.cuda.get_device_name(0)
                        if torch.cuda.is_available()
                        else None
                    ),
                }
            )
        except Exception as exc:
            environment["torch_error"] = repr(exc)
        atomic_json_dump(
            environment,
            self.config.output_root
            / "manifests"
            / "environment.json",
        )

        started = time.time()
        completed = {}

        self.logger.info("Phase 2A port ablation started.")
        completed["port_ablation"] = run_port_ablation(
            self.config,
            self.checkpoints,
            self.logger,
        )
        if self.stop_after == "port_ablation":
            return completed

        self.logger.info(
            "Phase 2A grouped split validation started."
        )
        completed["grouped_validation"] = (
            run_grouped_validation(
                self.config,
                self.checkpoints,
                self.logger,
            )
        )
        if self.stop_after == "grouped_validation":
            return completed

        self.logger.info("Phase 2A report generation started.")
        completed["report"] = build_report(self.config)

        run_summary = {
            "started_at_unix": started,
            "finished_at_unix": time.time(),
            "completed": completed,
            "gate": str(
                self.config.output_root / "phase2a_gate.json"
            ),
        }
        atomic_json_dump(
            run_summary,
            self.config.output_root
            / "manifests"
            / "run_summary.json",
        )
        self.logger.info(
            "Phase 2A finished with status: %s",
            completed["report"]["status"],
        )
        return run_summary
