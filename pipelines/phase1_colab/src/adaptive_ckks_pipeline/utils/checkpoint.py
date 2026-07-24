from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from .io_utils import atomic_json_dump, sha256_json


class CheckpointManager:
    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, section_name: str) -> Path:
        return self.checkpoint_dir / f"{section_name}.done.json"

    def is_valid(
        self,
        section_name: str,
        config_payload: dict[str, Any],
        required_outputs: Iterable[Path],
    ) -> bool:
        checkpoint_path = self.path_for(section_name)
        if not checkpoint_path.exists():
            return False
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if checkpoint.get("config_hash") != sha256_json(config_payload):
            return False
        return all(Path(path).exists() for path in required_outputs)

    def mark_done(
        self,
        section_name: str,
        config_payload: dict[str, Any],
        outputs: Iterable[Path],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        checkpoint_path = self.path_for(section_name)
        payload = {
            "section": section_name,
            "completed_at_unix": time.time(),
            "config_hash": sha256_json(config_payload),
            "outputs": [str(Path(path)) for path in outputs],
            "metadata": metadata or {},
        }
        atomic_json_dump(payload, checkpoint_path)
        return checkpoint_path

    def invalidate(self, section_name: str) -> None:
        path = self.path_for(section_name)
        if path.exists():
            path.unlink()
