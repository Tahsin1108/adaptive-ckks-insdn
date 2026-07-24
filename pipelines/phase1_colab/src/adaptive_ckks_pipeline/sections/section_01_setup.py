from __future__ import annotations

import json
from typing import Any

from ..config import PipelineConfig
from ..paths import PipelinePaths
from ..utils.checkpoint import CheckpointManager
from ..utils.io_utils import atomic_json_dump
from ..utils.repro import environment_manifest, seed_everything


SECTION = "section_01_setup"


def run(
    config: PipelineConfig,
    paths: PipelinePaths,
    checkpoints: CheckpointManager,
    logger,
) -> dict[str, Any]:
    output = paths.setup / "environment.json"
    payload = config.as_serializable_dict()

    if checkpoints.is_valid(SECTION, payload, [output]):
        logger.info("%s checkpoint valid; skipping.", SECTION)
        return {"status": "skipped", "output": str(output)}

    seed_everything(config.seed)
    environment = environment_manifest()
    environment["config"] = payload
    atomic_json_dump(environment, output)

    checkpoints.mark_done(
        SECTION,
        payload,
        [output],
        metadata={"environment": environment},
    )
    return {"status": "completed", "output": str(output)}
