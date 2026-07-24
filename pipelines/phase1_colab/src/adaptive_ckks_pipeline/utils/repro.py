from __future__ import annotations

import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import atomic_json_dump, sha256_file


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def environment_manifest() -> dict[str, Any]:
    import pandas as pd
    import sklearn
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import torch
        manifest.update({
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        })
    except Exception as exc:
        manifest["torch_error"] = repr(exc)
    try:
        import tenseal
        manifest["tenseal"] = getattr(tenseal, "__version__", "unknown")
    except Exception:
        manifest["tenseal"] = None
    return manifest


def build_file_manifest(root: Path, output_path: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() != output_path.resolve():
            files[str(path.relative_to(root))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    payload = {"root": str(root), "files": files}
    atomic_json_dump(payload, output_path)
    return payload
