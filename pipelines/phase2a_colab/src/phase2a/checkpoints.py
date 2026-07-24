from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from .io_utils import atomic_json_dump, sha256_json


class CheckpointManager:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.done.json"

    def valid(
        self,
        name: str,
        signature: dict[str, Any],
        outputs: Iterable[Path],
    ) -> bool:
        checkpoint = self.path(name)
        if not checkpoint.exists():
            return False
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        except Exception:
            return False
        if payload.get("signature_hash") != sha256_json(signature):
            return False
        return all(Path(output).exists() for output in outputs)

    def mark(
        self,
        name: str,
        signature: dict[str, Any],
        outputs: Iterable[Path],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        atomic_json_dump(
            {
                "name": name,
                "completed_at_unix": time.time(),
                "signature_hash": sha256_json(signature),
                "outputs": [str(path) for path in outputs],
                "metadata": metadata or {},
            },
            self.path(name),
        )

    def invalidate_prefix(self, prefix: str) -> None:
        for path in self.root.glob(f"{prefix}*.done.json"):
            path.unlink()
