"""Download the official research data and validate it."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
from src.config import (BOUNDS, DATASET_NAME, DATA_PATH, DATA_URL, FEATURES, PASS_MARK,
                        TARGET, TARGET_MAX)


def download_uci(path: Path = DATA_PATH) -> None:
    """Save exact official Portuguese-course CSV bytes; no synthetic fallback."""
    with urlopen(DATA_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    if "student.zip" in archive.namelist():
        archive = zipfile.ZipFile(io.BytesIO(archive.read("student.zip")))
    member = next(name for name in archive.namelist() if name.endswith("student-por.csv"))
    payload = archive.read(member)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.with_suffix(".source.json").write_text(json.dumps({
        "source_url": DATA_URL, "dataset": "UCI Student Performance, Portuguese language",
        "doi": "https://doi.org/10.24432/C5TG7T", "license": "CC BY 4.0",
        "synthetic": False, "sha256": hashlib.sha256(payload).hexdigest(),
    }, indent=2), encoding="utf-8")


def validate_data(frame: pd.DataFrame):
    """Keep only the declared numeric columns and build the pass label."""
    columns = FEATURES + [TARGET]
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")
    # Remove exact source duplicates before discarding non-predictive columns.
    original_count = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    duplicates = original_count - len(frame)
    frame = frame.loc[:, columns].apply(pd.to_numeric, errors="raise")
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values are not allowed.")
    if frame[TARGET].isna().any():
        raise ValueError("Final marks cannot be missing: they define the outcome.")
    for col, (lo, hi) in {**BOUNDS, TARGET: (0, TARGET_MAX)}.items():
        values = frame[col].dropna()
        if ((values < lo) | (values > hi)).any():
            raise ValueError(f"{col} must be between {lo} and {hi}.")
        if (values != np.floor(values)).any():
            raise ValueError(f"{col} must contain whole numbers.")
    y = frame[TARGET].ge(PASS_MARK).astype(int).rename("pass")
    return frame, y, {
        "rows": len(frame), "duplicates_removed": duplicates,
        "missing_inputs": int(frame[FEATURES].isna().sum().sum()),
        "pass_mark": PASS_MARK, "pass_count": int(y.sum()), "fail_count": int((1 - y).sum()),
        "target_definition": f"Pass = {TARGET} >= {PASS_MARK}; Fail = below {PASS_MARK}.",
    }


def load_data(path: Path = DATA_PATH):
    path = Path(path)
    if not path.exists():
        download_uci(path)
    frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    clean, y, metadata = validate_data(frame)
    metadata.update({
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "course": "Portuguese language",
        "dataset_name": DATASET_NAME,
        "source": "Official UCI Portuguese-language dataset; real observational records",
    })
    return clean, y, metadata
