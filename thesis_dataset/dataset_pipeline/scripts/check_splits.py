from pathlib import Path
from collections import Counter
import pandas as pd

# This file lives at:
# thesis_dataset/dataset_pipeline/scripts/check_splits.py
# So parents[2] = thesis_dataset/
DATA_PROCESSED = Path(__file__).resolve().parents[2] / "data_processed"

def main():
    all_path = DATA_PROCESSED / "supervised_corpus.csv"
    train_path = DATA_PROCESSED / "train.csv"
    test_path = DATA_PROCESSED / "test.csv"

    df_all = pd.read_csv(all_path)
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    print("[paths]")
    print(f"  all:   {all_path}")
    print(f"  train: {train_path}")
    print(f"  test:  {test_path}\n")

    print("[sizes]")
    print(f"  all:   {len(df_all)}")
    print(f"  train: {len(df_train)}")
    print(f"  test:  {len(df_test)}\n")

    print("[label distribution]")
    print("  all:  ", Counter(df_all["label"]))
    print("  train:", Counter(df_train["label"]))
    print("  test: ", Counter(df_test["label"]))

if __name__ == "__main__":
    main()
