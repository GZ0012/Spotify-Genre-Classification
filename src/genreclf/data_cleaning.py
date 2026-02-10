# src/genreclf/data_cleaning.py

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


# Columns that are numeric by definition (force dtype)
NUMERIC_COLS = [
    "popularity",
    "acousticness",
    "danceability",
    "duration_ms",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]

# Columns we never want to use as features (IDs / text fields / leakage-prone)
DEFAULT_DROP_COLS = [
    "instance_id",
    "artist_name",
    "track_name",
    "obtained_date",
]


def load_and_clean(
    csv_path: str | Path,
    target_col: str = "music_genre",
    drop_cols: list[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load music dataset and apply minimal, robust cleaning:
      - drop high-leakage/text/id columns
      - coerce numeric columns (including tempo) to numeric dtype
      - convert obvious invalid numeric placeholders to NaN
      - drop rows with missing target

    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)


    drop_cols = drop_cols if drop_cols is not None else DEFAULT_DROP_COLS
    existing_drop = [c for c in drop_cols if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    if target_col not in df.columns:
        raise ValueError(
            f"target_col='{target_col}' not found in columns: {list(df.columns)}"
        )


    obj_cols = df.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()

    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


    # duration_ms sometimes has -1 (invalid)
    if "duration_ms" in df.columns:
        df.loc[df["duration_ms"] <= 0, "duration_ms"] = pd.NA

    # popularity should be 0~100 typically; out-of-range -> NaN (optional but safe)
    if "popularity" in df.columns:
        df.loc[(df["popularity"] < 0) | (df["popularity"] > 100), "popularity"] = pd.NA

    # tempo should be positive; non-positive -> NaN
    if "tempo" in df.columns:
        df.loc[df["tempo"] <= 0, "tempo"] = pd.NA



    df = df.dropna(subset=[target_col])

   
    y = df[target_col].astype(str)
    X = df.drop(columns=[target_col])

    return X, y
