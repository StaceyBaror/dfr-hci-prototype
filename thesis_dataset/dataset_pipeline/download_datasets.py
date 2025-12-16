#!/usr/bin/env python
"""
download_datasets.py

Download publicly available corpora used in the thesis dataset pipeline.

Current behaviour (safe to run as-is):
- Downloads the UCI SMS Spam Collection dataset and stores it under:
    thesis_dataset/data_raw/sms_spam/SMSSpamCollection

You can extend this script with additional public datasets (e.g. Enron with
categories, phishing URL feeds) as needed.

This script is designed to be safe for a public GitHub repository:
- It only downloads from public URLs at runtime.
- It does NOT ship raw datasets in the repo.
"""

import argparse
import os
from pathlib import Path
import zipfile

import requests


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# Root of the thesis_dataset project (this file lives in thesis_dataset/dataset_pipeline)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data_raw"
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

# Public dataset URLs
UCI_SMS_SPAM_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
)


# --------------------------------------------------------------------------
# Utility functions
# --------------------------------------------------------------------------

def download_file(url: str, dest: Path, overwrite: bool = False) -> Path:
    """
    Download a file from `url` to `dest`.

    Parameters
    ----------
    url : str
        Source URL.
    dest : Path
        Destination file path.
    overwrite : bool
        If False and dest already exists, the file is not downloaded again.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not overwrite:
        print(f"[download] Skipping existing file: {dest}")
        return dest

    print(f"[download] GET {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    with open(dest, "wb") as f:
        f.write(resp.content)

    print(f"[download] Saved to {dest}")
    return dest


# --------------------------------------------------------------------------
# Dataset-specific downloaders
# --------------------------------------------------------------------------

def download_uci_sms_spam() -> None:
    """
    Download and extract the UCI SMS Spam Collection dataset.

    Output layout:
        thesis_dataset/data_raw/sms_spam/SMSSpamCollection
    """
    target_dir = DATA_RAW_DIR / "sms_spam"
    target_dir.mkdir(parents=True, exist_ok=True)

    zip_path = target_dir / "smsspamcollection.zip"
    download_file(UCI_SMS_SPAM_URL, zip_path)

    # Extract only if SMSSpamCollection not already present
    collection_path = target_dir / "SMSSpamCollection"
    if collection_path.exists():
        print(f"[sms_spam] SMSSpamCollection already present at {collection_path}")
        return

    print(f"[sms_spam] Extracting {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)

    if not collection_path.exists():
        raise FileNotFoundError(
            f"Expected SMSSpamCollection in {target_dir}, "
            f"but it was not found after extraction."
        )

    print(f"[sms_spam] Done. Raw file at: {collection_path}")


def download_enron_with_categories() -> None:
    """
    OPTIONAL stub for Enron with categories (multi-user, email corpus).

    Intentionally left as a stub, because:
    - The Enron corpus is relatively large.
    - You may want to control exactly how you fetch and process it.
    - Different Enron variants exist.

    If you decide to integrate it, you can implement something like:
        url = "http://bailando.sims.berkeley.edu/enron/enron_with_categories.tar.gz"
        dest = DATA_RAW_DIR / "enron" / "enron_with_categories.tar.gz"
        download_file(url, dest)
        # then tarfile.open(...).extractall(...)

    For now, this function is a no-op and just documents where to hook in.
    """
    print("[enron] Stub only. Implement download logic here if you need Enron.")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download public datasets into thesis_dataset/data_raw/"
    )
    parser.add_argument(
        "--include-enron",
        action="store_true",
        help="Also call the (stub) Enron downloader so you can implement it later.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"[info] Project root: {PROJECT_ROOT}")
    print(f"[info] Data raw dir: {DATA_RAW_DIR}")

    # Always download SMS spam (small and quick)
    download_uci_sms_spam()

    # Optional hook for Enron / other corpora
    if args.include_enron:
        download_enron_with_categories()


if __name__ == "__main__":
    main()
