from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


EXPECTED_FILE_PATTERNS = {
    "normal": re.compile(r"normal.*\.csv$", re.I),
    "ovs": re.compile(r"ovs.*\.csv$", re.I),
    "metasploitable": re.compile(r"meta.*\.csv$", re.I),
}

IDENTIFIER_PATTERNS = [
    r"(^|_)flow_?id($|_)",
    r"(^|_)(src|source)_?ip($|_)",
    r"(^|_)(dst|dest|destination)_?ip($|_)",
    r"(^|_)timestamp($|_)",
    r"(^|_)time_?stamp($|_)",
]


def discover_insdn_csvs(root: Path) -> dict[str, Path]:
    root = root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    csvs = sorted(root.rglob("*.csv"))
    found = {}
    for key, pattern in EXPECTED_FILE_PATTERNS.items():
        candidates = [path for path in csvs if pattern.search(path.name)]
        if candidates:
            found[key] = candidates[0]
    if len(found) != 3:
        listing = "\n".join(str(path) for path in csvs[:100])
        raise FileNotFoundError(
            "Could not identify all expected InSDN CSV files.\n"
            f"Detected keys: {sorted(found)}\nFiles:\n{listing}"
        )
    return found


def normalize_column_name(name: Any) -> str:
    text = str(name).replace("\ufeff", "").strip()
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


def make_unique(names: Iterable[str]) -> list[str]:
    counts = {}
    output = []
    for name in names:
        count = counts.get(name, 0)
        output.append(name if count == 0 else f"{name}__{count}")
        counts[name] = count + 1
    return output


def find_label_column(columns: Iterable[str]) -> str | None:
    candidates = {
        "label", "class", "attack", "category", "attack_type",
        "traffic_type", "target", "type",
    }
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    for column in columns:
        low = column.lower()
        if "label" in low or "attack" in low:
            return column
    return None


def normalize_attack_label(value: Any, source_key: str) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "Normal" if source_key == "normal" else "Unknown"
    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")
    if (
        value in {"0", "normal", "benign", "legitimate", "background"}
        or "normal" in value
        or "benign" in value
    ):
        return "Normal"
    if "ddos" in value:
        return "DDoS"
    if re.search(r"(^|_)dos($|_)", value):
        return "DoS"
    if any(token in value for token in ("probe", "scan", "recon")):
        return "Probe"
    if any(token in value for token in ("brute", "bfa", "password")):
        return "BruteForce"
    if any(token in value for token in ("web", "xss", "sql")):
        return "WebAttack"
    if "bot" in value:
        return "Botnet"
    if any(token in value for token in ("exploit", "r2l", "u2r")):
        return "Exploitation"
    return re.sub(r"_+", " ", value).title().replace(" ", "")


def is_identifier_column(name: str) -> bool:
    low = name.lower()
    return any(re.search(pattern, low) for pattern in IDENTIFIER_PATTERNS)


def numeric_frame(
    frame: pd.DataFrame,
    mask: pd.Series,
    columns: list[str],
) -> pd.DataFrame:
    return (
        frame.loc[mask, columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
