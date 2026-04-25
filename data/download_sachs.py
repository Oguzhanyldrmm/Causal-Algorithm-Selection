"""
Download the CHILD benchmark dataset and save it as CSV.

Source:
https://raw.githubusercontent.com/mauro-idsia/blip/master/data/child-5000.dat

Notes:
- The raw file is whitespace-delimited.
- The first data row stores per-variable arities, not an observation.
"""

from __future__ import annotations

from io import StringIO

import pandas as pd

CHILD_DATA_URL = "https://raw.githubusercontent.com/mauro-idsia/blip/master/data/child-5000.dat"
OUTPUT_PATH = "data/child.csv"


def _looks_like_arity_row(df: pd.DataFrame) -> bool:
    if len(df) < 2:
        return False
    first_row = df.iloc[0]
    remaining = df.iloc[1:]
    expected = remaining.max(axis=0) + 1
    return bool((first_row == expected).all())


def load_child_dataframe() -> pd.DataFrame:
    raw_text = pd.read_csv(CHILD_DATA_URL, header=None).iloc[:, 0].str.cat(sep="\n")
    df = pd.read_csv(StringIO(raw_text), sep=r"\s+")
    if _looks_like_arity_row(df):
        df = df.iloc[1:].reset_index(drop=True)
    return df


def main() -> None:
    df = load_child_dataframe()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"CHILD dataset saved to {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())


if __name__ == "__main__":
    main()
