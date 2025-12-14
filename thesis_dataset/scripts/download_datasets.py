import os
import requests

RAW_DIR = os.path.join("..", "data_raw")
os.makedirs(RAW_DIR, exist_ok=True)


def download_file(url, out_path):
    if os.path.exists(out_path):
        print(f"[SKIP] {out_path} already exists.")
        return
    print(f"[DOWNLOAD] {url} -> {out_path}")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    print(f"[OK] Saved {out_path}")


def main():
    # 1) UCI SMS Spam Collection (for Identity theft + Benign micro-messages)
    sms_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    download_file(sms_url, os.path.join(RAW_DIR, "smsspamcollection.zip"))

    # 2) UCI Phishing Websites Dataset (for Phishing URLs)
    phishing_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00327/TrainingDataset.arff"
    download_file(phishing_url, os.path.join(RAW_DIR, "phishing_training.arff"))

    # NOTE: The following require manual download via browser/Kaggle:
    # - Enron email dataset (Benign)
    # - Fraudulent Email Corpus (Fraud)
    # - Phishing Email: 11 Curated Datasets (Phishing + Impersonation)
    print("\n[MANUAL ACTION REQUIRED]")
    print("1) Download Enron email dataset from:")
    print("   https://www.cs.cmu.edu/~enron/")
    print("   Save/extract it under data_raw/enron/")
    print("2) Download Fraudulent Email Corpus from Kaggle:")
    print("   https://www.kaggle.com/datasets/rtatman/fraudulent-email-corpus")
    print("   Extract under data_raw/fraudulent_emails/")
    print("3) Download 'Phishing Email: 11 Curated Datasets' from Figshare:")
    print("   Save/extract under data_raw/phishing_11_corpora/")

if __name__ == "__main__":
    main()
