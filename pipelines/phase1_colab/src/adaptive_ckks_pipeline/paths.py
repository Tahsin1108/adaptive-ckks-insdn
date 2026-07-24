from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelinePaths:
    root: Path
    checkpoints: Path
    logs: Path
    manifests: Path
    setup: Path
    audit: Path
    preprocessing: Path
    linear: Path
    neural: Path
    export: Path
    shared: Path

    @classmethod
    def create(cls, root: Path) -> "PipelinePaths":
        root = root.expanduser().resolve()
        mapping = {
            "checkpoints": root / "checkpoints",
            "logs": root / "logs",
            "manifests": root / "manifests",
            "setup": root / "01_setup",
            "audit": root / "02_audit",
            "preprocessing": root / "03_preprocessing",
            "linear": root / "04_linear",
            "neural": root / "05_neural",
            "export": root / "06_export",
            "shared": root / "shared",
        }
        root.mkdir(parents=True, exist_ok=True)
        for path in mapping.values():
            path.mkdir(parents=True, exist_ok=True)
        return cls(root=root, **mapping)
