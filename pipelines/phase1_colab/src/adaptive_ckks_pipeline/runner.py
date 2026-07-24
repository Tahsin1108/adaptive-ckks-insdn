from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .paths import PipelinePaths
from .utils.checkpoint import CheckpointManager
from .utils.io_utils import atomic_json_dump
from .utils.repro import build_file_manifest

from .sections import (
    section_01_setup,
    section_02_audit,
    section_03_preprocessing,
    section_04_linear,
    section_05_neural,
    section_06_export,
)


class PipelineRunner:
    SECTION_ORDER = [
        ("section_01_setup", section_01_setup),
        ("section_02_audit", section_02_audit),
        ("section_03_preprocessing", section_03_preprocessing),
        ("section_04_linear", section_04_linear),
        ("section_05_neural", section_05_neural),
        ("section_06_export", section_06_export),
    ]

    def __init__(
        self,
        config: PipelineConfig,
        force_section: str | None = None,
        stop_after: str | None = None,
    ):
        self.config = config
        self.paths = PipelinePaths.create(config.project_root)
        self.checkpoints = CheckpointManager(self.paths.checkpoints)
        self.force_section = force_section
        self.stop_after = stop_after
        self.logger = self._build_logger()

    def _build_logger(self) -> logging.Logger:
        logger = logging.getLogger("adaptive_ckks_pipeline")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        logger.addHandler(stream)
        file_handler = logging.FileHandler(
            self.paths.logs / "pipeline.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger

    def run(self) -> dict[str, Any]:
        started = time.time()
        completed = []

        if self.force_section:
            self.checkpoints.invalidate(self.force_section)

        for section_name, module in self.SECTION_ORDER:
            self.logger.info("Starting %s", section_name)
            result = module.run(
                config=self.config,
                paths=self.paths,
                checkpoints=self.checkpoints,
                logger=self.logger,
            )
            completed.append({
                "section": section_name,
                "result": result,
            })
            if self.stop_after == section_name:
                self.logger.info("Stopping after %s", section_name)
                break

        manifest_path = self.paths.manifests / "generated_files_manifest.json"
        build_file_manifest(self.paths.root, manifest_path)

        run_summary = {
            "started_at_unix": started,
            "finished_at_unix": time.time(),
            "completed_sections": completed,
            "project_root": str(self.paths.root),
            "phase1_gate": str(
                self.paths.export / "phase1_gate.json"
            ),
        }
        atomic_json_dump(
            run_summary,
            self.paths.manifests / "run_summary.json",
        )
        self.logger.info("Pipeline finished.")
        return run_summary
