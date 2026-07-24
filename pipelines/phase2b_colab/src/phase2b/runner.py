from __future__ import annotations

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
import psutil
import tenseal

from .checkpoints import CheckpointManager
from .config import Phase2BConfig
from .context_validation import run_context_validation
from .fidelity import run_fidelity_stage
from .io_utils import atomic_json_dump, build_file_manifest
from .packing import run_packing_stage
from .profile_freeze import run_profile_freeze
from .report import build_report


class Phase2BRunner:
    STAGES = (
        "profile_freeze",
        "context_validation",
        "linear_fidelity",
        "linear_packing",
        "square_fidelity",
        "square_packing",
        "report",
    )

    def __init__(
        self,
        config: Phase2BConfig,
        force_section: str | None = None,
        force_all: bool = False,
        stop_after: str | None = None,
    ):
        self.config = config
        self.force_section = force_section
        self.force_all = force_all
        self.stop_after = stop_after
        self._create_directories()
        self.checkpoints = CheckpointManager(
            config.output_root / "checkpoints"
        )
        self.logger = self._logger()

    def _create_directories(self):
        for relative in (
            "checkpoints",
            "logs",
            "manifests",
            "01_profiles",
            "02_context_validation",
            "03_linear_fidelity",
            "04_linear_packing",
            "05_square_fidelity",
            "06_square_packing",
            "07_statistics",
            "tables",
            "figures",
            "final_profiles",
        ):
            (self.config.output_root / relative).mkdir(
                parents=True, exist_ok=True
            )

    def _logger(self):
        logger = logging.getLogger("phase2b")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)
        file_handler = logging.FileHandler(
            self.config.output_root / "logs" / "phase2b.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def _validate_inputs(self):
        required = [
            self.config.phase1_root
            / "shared"
            / "processed_arrays.npz",
            self.config.phase1_root
            / "04_linear"
            / "linear_feature_sweep.csv",
            self.config.phase1_root
            / "04_linear"
            / "linear_models.joblib",
            self.config.phase1_root
            / "06_export"
            / "best_square_mlp_export.npz",
            self.config.phase1_root
            / "Phase2_CKKS"
            / "phase2a_gate.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing required artifacts:\n" + "\n".join(missing)
            )

    def run(self) -> dict[str, Any]:
        self._validate_inputs()
        if self.force_all:
            self.checkpoints.invalidate_all()
        elif self.force_section:
            self.checkpoints.invalidate_prefix(self.force_section)

        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "psutil": psutil.__version__,
            "tenseal": getattr(tenseal, "__version__", "unknown"),
            "config": self.config.as_dict(),
            "security_note": (
                "Contexts are created using TenSEAL/Microsoft SEAL's "
                "default security validation. Secret keys are ephemeral "
                "and are not written to the results directory."
            ),
        }
        atomic_json_dump(
            environment,
            self.config.output_root
            / "manifests"
            / "environment.json",
        )

        started = time.time()
        completed = {}

        completed["profile_freeze"] = run_profile_freeze(
            self.config, self.checkpoints, self.logger
        )
        if self.stop_after == "profile_freeze":
            return completed

        completed["context_validation"] = run_context_validation(
            self.config, self.checkpoints, self.logger
        )
        if self.stop_after == "context_validation":
            return completed

        completed["linear_fidelity"] = run_fidelity_stage(
            self.config, self.checkpoints, self.logger, "linear"
        )
        if self.stop_after == "linear_fidelity":
            return completed

        completed["linear_packing"] = run_packing_stage(
            self.config, self.checkpoints, self.logger, "linear"
        )
        if self.stop_after == "linear_packing":
            return completed

        completed["square_fidelity"] = run_fidelity_stage(
            self.config, self.checkpoints, self.logger, "square"
        )
        if self.stop_after == "square_fidelity":
            return completed

        completed["square_packing"] = run_packing_stage(
            self.config, self.checkpoints, self.logger, "square"
        )
        if self.stop_after == "square_packing":
            return completed

        completed["report"] = build_report(self.config)

        run_summary = {
            "started_at_unix": started,
            "finished_at_unix": time.time(),
            "preset": self.config.preset,
            "completed": completed,
            "gate": str(
                self.config.output_root / "phase2b_gate.json"
            ),
        }
        atomic_json_dump(
            run_summary,
            self.config.output_root
            / "manifests"
            / "run_summary.json",
        )
        build_file_manifest(
            self.config.output_root,
            self.config.output_root
            / "manifests"
            / "generated_files_manifest.json",
        )
        self.logger.info(
            "Phase 2B finished: %s",
            completed["report"]["status"],
        )
        return run_summary
