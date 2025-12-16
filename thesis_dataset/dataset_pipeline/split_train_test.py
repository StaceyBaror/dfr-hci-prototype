#!/usr/bin/env python
"""
split_train_test.py

Split the canonical supervised corpus into train/test CSVs.

Default behaviour:
- Input:  thesis_dataset/data_processed/supervised_corpus.csv
- Output: thesis_dataset/data_processed/train.csv
          thesis_dataset/data_processed/test.csv

The split is:
- Stratified by label (to keep class balance stable)
- Reproducible via a fixed random seed
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data_processed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stratified train/test split for the supervised corpus."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_PROCESSED_DIR / "supervised_corpus.csv"),
        help="Path to the canonical supervised corpus CSV.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of the dataset to include in the test split (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input corpus not found at {input_path}. "
            f"Run preprocess.py first."
        )

    df = pd.read_csv(input_path)
    if "label" not in df.columns:
        raise ValueError(
            f"Expected a 'label' column in {input_path}, got columns: {list(df.columns)}"
        )

    print(f"[split] Loaded {len(df)} rows from {input_path}")

    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=df["label"],
    )

    train_out = DATA_PROCESSED_DIR / "train.csv"
    test_out = DATA_PROCESSED_DIR / "test.csv"

    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)

    print(f"[split] Wrote train set: {train_out} (n={len(train_df)})")
    print(f"[split] Wrote test set:  {test_out} (n={len(test_df)})")


if __name__ == "__main__":
    main()
