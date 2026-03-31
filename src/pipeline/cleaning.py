from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def load_raw_files(raw_dir: Path, patterns: Iterable[str] = ("*.csv", "*.txt")) -> list[pd.DataFrame]:
    """Load tabular files from the raw directory."""
    frames: list[pd.DataFrame] = []
    for pattern in patterns:
        for file_path in raw_dir.glob(pattern):
            sep = ";" if file_path.suffix.lower() == ".txt" else ","
            frame = pd.read_csv(file_path, sep=sep, encoding="utf-8", engine="python")
            frame.columns = [str(c).strip().lower() for c in frame.columns]
            frames.append(frame)
    return frames


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning and null handling."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    for column in out.select_dtypes(include=["object"]).columns:
        out[column] = out[column].astype(str).str.strip()
        out[column] = out[column].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    for column in out.select_dtypes(include=["number"]).columns:
        out[column] = out[column].fillna(out[column].median())

    for column in out.select_dtypes(include=["object"]).columns:
        mode = out[column].mode(dropna=True)
        out[column] = out[column].fillna(mode.iloc[0] if not mode.empty else "unknown")

    return out
