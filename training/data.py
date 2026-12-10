"""Data loading and validation for the de-identified training CSV."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from training.features import PANEL_KEYS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/immune_age_deidentified.csv"
REQUIRED_META = ["subject_id", "age", "sex"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path | str = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (full frame, target, model matrix).

    The matrix columns are exactly ``PANEL_KEYS`` in the declared order.  This
    order is stored in metadata and re-checked at application startup.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"De-identified dataset not found: {path}. Run "
            "`python -m scripts.make_deidentified_data` first."
        )

    df = pd.read_csv(path)
    missing = [c for c in [*REQUIRED_META, *PANEL_KEYS] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    if df[["age", *PANEL_KEYS]].isna().any().any():
        raise ValueError("Dataset contains missing values in age or model features")
    if not df[["age", *PANEL_KEYS]].apply(pd.api.types.is_numeric_dtype).all():
        raise ValueError("Age and model features must be numeric")
    if not df["age"].between(18, 100).all():
        raise ValueError("Age outside the expected 18-100 range")

    X = df[PANEL_KEYS].astype(float).copy()
    y = df["age"].astype(float).copy()
    return df, y, X
