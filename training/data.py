"""Data loading, validation and descriptive audit for the de-identified cohort."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from training.features import RAW_TO_KEY

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/immune_age_deidentified.csv"
REQUIRED_META = ["subject_id", "age", "sex"]
CANDIDATES = list(RAW_TO_KEY.values())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path | str = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (full frame, target, full candidate matrix).

    All candidate markers are returned; panel selection happens inside CV.
    Nothing in this loader chooses features or uses test data.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"De-identified dataset not found: {path}. Run "
            "`python -m scripts.make_deidentified_data` first."
        )

    df = pd.read_csv(path)
    missing = [c for c in [*REQUIRED_META, *CANDIDATES] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty")
    numeric_cols = ["age", *CANDIDATES]
    if df[numeric_cols].isna().any().any():
        raise ValueError("Dataset contains missing values in age or model features")
    if not df[numeric_cols].apply(pd.api.types.is_numeric_dtype).all():
        raise ValueError("Age and model features must be numeric")
    numeric_values = df[numeric_cols].to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Dataset contains NaN/Inf in age or model features")
    if not df["age"].between(18, 100).all():
        raise ValueError("Age outside the expected 18-100 range")

    X = df[CANDIDATES].astype(float).copy()
    y = df["age"].astype(float).copy()
    return df, y, X


def audit_dataset(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Descriptive data audit; no imputation, filtering or outlier removal."""
    numeric = X.astype(float)
    corr = numeric.corr().to_numpy() if len(numeric.columns) > 1 else np.zeros((1, 1))
    correlated = []
    for i in range(len(numeric.columns)):
        for j in range(i + 1, len(numeric.columns)):
            if abs(float(corr[i, j])) > 0.85:
                correlated.append(
                    {
                        "feature_a": numeric.columns[i],
                        "feature_b": numeric.columns[j],
                        "r": round(float(corr[i, j]), 3),
                    }
                )

    iqr_flags = {}
    for col in numeric.columns:
        series = numeric[col]
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_flags[col] = int(((series < lower) | (series > upper)).sum())

    percentage_violations = []
    for col in numeric.columns:
        if col.endswith("_pct"):
            lo, hi = float(numeric[col].min()), float(numeric[col].max())
            if lo < 0 or hi > 100:
                percentage_violations.append({"feature": col, "min": lo, "max": hi})
    absolute_violations = []
    for col in numeric.columns:
        if col.endswith("_abs") and float(numeric[col].min()) < 0:
            absolute_violations.append({"feature": col, "min": float(numeric[col].min())})

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_candidates": int(X.shape[1]),
        "n_missing_total": int(df.isna().sum().sum()),
        "n_duplicate_subject_ids": int(df["subject_id"].duplicated().sum()) if "subject_id" in df else None,
        "n_duplicate_feature_rows": int(df[numeric.columns.tolist()].duplicated().sum()),
        "n_duplicate_complete_rows": int(df.duplicated().sum()),
        "age": {
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": round(float(y.mean()), 3),
            "sd": round(float(y.std(ddof=1)), 3),
            "q25": float(y.quantile(0.25)),
            "median": float(y.quantile(0.50)),
            "q75": float(y.quantile(0.75)),
        },
        "sex_counts": {str(k): int(v) for k, v in df["sex"].value_counts().items()} if "sex" in df else {},
        "iqr_outlier_flags_per_feature": iqr_flags,
        "correlated_pairs_abs_gt_0_85": correlated,
        "percentage_violations": percentage_violations,
        "absolute_violations": absolute_violations,
        "outlier_policy": "flag only; no samples or values are removed",
        "missing_policy": "none present; no imputation in v3 pipeline",
    }
