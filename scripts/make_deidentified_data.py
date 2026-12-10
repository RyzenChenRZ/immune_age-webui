"""Create a de-identified, analysis-ready CSV from the private raw Excel.

Usage:
    python -m scripts.make_deidentified_data
    python -m scripts.make_deidentified_data --input data/private/source_raw.xlsx

The output has no names, dates, serial numbers or free text.  Rows are shuffled
with a fixed seed before subject IDs are assigned so that the original row order
cannot be used to re-link records.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from training.features import IDENTIFIER_COLUMNS, RAW_TO_KEY

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/private/source_raw.xlsx"
OUTPUT = ROOT / "data/immune_age_deidentified.csv"
SHUFFLE_SEED = 20261203
EXPECTED_ROWS = 125


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Raw data not found: {args.input}")

    raw = pd.read_excel(args.input)
    unnamed = [c for c in raw.columns if str(c).startswith("Unnamed")]
    if unnamed:
        raw = raw.drop(columns=unnamed)

    rename = {**IDENTIFIER_COLUMNS, **RAW_TO_KEY}
    missing = [c for c in rename if c not in raw.columns]
    unknown = [c for c in raw.columns if c not in rename]
    if missing:
        raise SystemExit(f"Missing expected columns: {missing}")
    if unknown:
        raise SystemExit(f"Unexpected raw columns (refusing to guess): {unknown}")

    df = raw.rename(columns=rename)
    df = df.drop(columns=["subject_id_raw", "date", "name"]).copy()

    if df.isna().any().any():
        raise SystemExit("Unexpected missing values; refusing to drop rows or impute without protocol approval")

    if len(df) != EXPECTED_ROWS:
        raise SystemExit(f"Expected {EXPECTED_ROWS} complete rows, found {len(df)}")

    sex_map = {"男": "male", "女": "female", "male": "male", "female": "female"}
    df["sex"] = df["sex"].map(sex_map)
    if df["sex"].isna().any():
        raise SystemExit("Unexpected sex coding; expected 男/女")

    # Shuffle before assigning IDs to break the original row order.
    df = df.sample(frac=1.0, random_state=SHUFFLE_SEED).reset_index(drop=True)
    df.insert(0, "subject_id", [f"S{i:03d}" for i in range(1, len(df) + 1)])

    feature_order = list(RAW_TO_KEY.values())
    output_cols = ["subject_id", "age", "sex", *feature_order]
    df = df[output_cols]

    # Basic sanity checks before writing.
    numeric = df.drop(columns=["subject_id", "sex"])
    if not numeric.apply(pd.api.types.is_numeric_dtype).all():
        raise SystemExit("Non-numeric value found in feature columns")
    if numeric.isna().any().any():
        raise SystemExit("Unexpected missing values after cleaning")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")

    print(f"Wrote {args.output}")
    print(f"rows={len(df)} cols={len(df.columns)} age={df.age.min()}-{df.age.max()}")
    print(f"sex={df.sex.value_counts().to_dict()}")
    print("identifiers removed: 序号/日期/姓名; rows shuffled; IDs re-assigned")


if __name__ == "__main__":
    main()
