#!/usr/bin/env python
"""
preprocess.py

Build a supervised corpus from raw public datasets.

Current implementation:
- Reads the UCI SMS Spam Collection from:
    thesis_dataset/data_raw/sms_spam/SMSSpamCollection
- Maps raw labels ("ham", "spam") to your canonical labels using:
    thesis_dataset/dataset_pipeline/label_mapping.json
- Writes a canonical CSV:
    thesis_dataset/data_processed/supervised_corpus.csv
    with columns: ["text", "label"]

You can extend this script to:
- Incorporate additional corpora (e.g., Enron, phishing URLs).
- Apply more complex preprocessing (token cleaning, deduplication).
"""

import argparse
import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data_processed"
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

PIPELINE_DIR = PROJECT_ROOT / "dataset_pipeline"
LABEL_MAPPING_PATH = PIPELINE_DIR / "label_mapping.json"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def load_label_mapping(path: Path) -> dict:
    """
    Load a JSON mapping from raw labels to canonical labels.

    Example (minimal):

        {
            "ham": "Benign",
            "spam": "Phishing"
        }

    For your full thesis mapping, extend this with:
        - "phishing" -> "Phishing"
        - "impersonation" -> "Impersonation"
        - "identity_theft" -> "Identity theft"
        - "fraud" -> "Fraud"
        - etc.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Label mapping file not found at {path}. "
            f"Create it before running this script."
        )

    with open(path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, dict):
        raise ValueError(f"label_mapping.json must contain a JSON object, got: {type(mapping)}")

    return mapping


def load_sms_spam(raw_dir: Path, label_mapping: dict) -> pd.DataFrame:
    """
    Load and map the UCI SMS Spam Collection.

    Parameters
    ----------
    raw_dir : Path
        Path to thesis_dataset/data_raw/sms_spam
    label_mapping : dict
        Mapping from raw labels ("ham", "spam") to canonical labels.

    Returns
    -------
    DataFrame with columns ["text", "label"]
    """
    src = raw_dir / "sms_spam" / "SMSSpamCollection"
    if not src.exists():
        raise FileNotFoundError(
            f"Expected SMSSpamCollection at {src}. "
            f"Run download_datasets.py first."
        )

    texts = []
    labels = []

    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            # Format: "label<TAB>message"
            try:
                raw_label, msg = line.split("\t", 1)
            except ValueError:
                # Skip malformed lines
                continue

            if raw_label not in label_mapping:
                # If you want to be strict, raise instead:
                # raise KeyError(f"Raw label {raw_label!r} missing in label_mapping.json")
                # For now, we just skip unknown labels
                continue

            canonical_label = label_mapping[raw_label]
            texts.append(msg)
            labels.append(canonical_label)

    df = pd.DataFrame({"text": texts, "label": labels})
    return df


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def build_supervised_corpus() -> Path:
    """
    Build the canonical supervised corpus by combining public sources.

    For now:
    - Only UCI SMS Spam Collection is used.
    - You can extend this function with additional `load_*` calls and `pd.concat`.

    Returns
    -------
    Path
        Path to the written supervised_corpus.csv file.
    """
    label_mapping = load_label_mapping(LABEL_MAPPING_PATH)

    # 1) Load SMS spam
    print("[preprocess] Loading UCI SMS Spam Collection …")
    df_sms = load_sms_spam(DATA_RAW_DIR, label_mapping)
    print(f"[preprocess] SMS spam: {len(df_sms)} rows")

    # 2) TODO: Extend here with additional corpora
    #    Example:
    #       df_enron = load_enron(DATA_RAW_DIR, label_mapping)
    #       df_custom = load_custom_corpus(DATA_RAW_DIR, label_mapping)
    #       df = pd.concat([df_sms, df_enron, df_custom], ignore_index=True)
    df = df_sms.copy()

    # 3) Basic cleanup: drop empty texts, strip whitespace
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    out_path = DATA_PROCESSED_DIR / "supervised_corpus.csv"
    df.to_csv(out_path, index=False)

    print(f"[preprocess] Wrote supervised corpus: {out_path} (n={len(df)})")
    print("[preprocess] Columns:", list(df.columns))
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess raw datasets into a canonical supervised corpus."
    )
    return parser.parse_args()


def main() -> None:
    _ = parse_args()
    build_supervised_corpus()


if __name__ == "__main__":
    main()
