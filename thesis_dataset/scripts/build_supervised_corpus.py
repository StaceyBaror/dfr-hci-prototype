import re
import zipfile
import tarfile
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------------------
# Paths and configuration
# --------------------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data_raw"
PROC_DIR = BASE_DIR / "data_processed"
PROC_DIR.mkdir(exist_ok=True, parents=True)

OUT_PATH = PROC_DIR / "supervised_corpus.csv"

TARGET_COUNTS = {
    "phishing": 1250,
    "impersonation": 900,
    "identity_theft": 750,
    "fraud": 850,
    "benign": 1300,
}


# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Normalize whitespace and ensure text is a clean single string."""
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def choose_text_column(df: pd.DataFrame):
    """
    Heuristically pick a 'text-like' column from a CSV.
    """
    candidates_by_name = [
        "text", "Text",
        "email", "Email", "Email Text", "EmailText",
        "message", "Message",
        "body", "Body",
        "content", "Content",
        "complaint_what_happened", "complaint", "description",
    ]
    for name in candidates_by_name:
        if name in df.columns:
            return name

    # Otherwise, pick the string column with the longest average length
    best_col = None
    best_len = -1
    for col in df.columns:
        if df[col].dtype == object:
            avg_len = df[col].dropna().astype(str).str.len().mean()
            if avg_len > best_len:
                best_len = avg_len
                best_col = col
    return best_col


# --------------------------------------------------------------------------------------
# SOURCE 1: SMS SPAM COLLECTION (benign + identity_theft micro-messages)
# --------------------------------------------------------------------------------------

def load_sms_spam(max_samples=None):
    """
    Load SMSSpamCollection from data_raw/ (or extract from smsspamcollection.zip).
    Map:
      - ham   -> benign
      - spam mentioning account/bank/verify/etc. -> identity_theft
    """
    zip_path = RAW_DIR / "smsspamcollection.zip"
    out_file = RAW_DIR / "SMSSpamCollection"

    if zip_path.exists() and not out_file.exists():
        print("[INFO] Extracting SMSSpamCollection from zip...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(RAW_DIR)

    rows = []
    if not out_file.exists():
        print("[WARN] SMSSpamCollection not found, skip SMS dataset.")
        return rows

    with open(out_file, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("\t", 1)
            if len(parts) != 2:
                continue
            label_raw, text = parts
            text = normalize_text(text)
            rows.append({"label_raw": label_raw, "text": text})

            if max_samples is not None and len(rows) >= max_samples:
                break

    print(f"[INFO] SMS dataset: loaded {len(rows)} raw rows")
    return rows


# --------------------------------------------------------------------------------------
# SOURCE 2: PHISHING 11 CSV CORPORA (phishing + impersonation)
# --------------------------------------------------------------------------------------

def load_phishing_11_csv(root: Path, max_samples=50000):
    """
    Load phishing + impersonation from CSVs in phishing_11_corpora.
    Files like:
      CEAS_08.csv, Enron.csv, Ling.csv, Nazario.csv, Nigerian_Fraud.csv, TREC_07.csv, etc.

    Heuristic:
      - If text mentions CEO / invoice / payment / supplier / vendor -> impersonation
      - Otherwise -> phishing
    """
    samples = []
    if not root.exists():
        print("[WARN] phishing_11_corpora folder not found.")
        return samples

    csv_files = list(root.glob("*.csv"))
    if not csv_files:
        print("[WARN] No CSV files found in phishing_11_corpora.")
        return samples

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[WARN] Failed to read {csv_path.name}: {e}")
            continue

        text_col = choose_text_column(df)
        if text_col is None:
            print(f"[WARN] No obvious text column in {csv_path.name}, skipping.")
            continue

        start_count = len(samples)
        for _, row in df.iterrows():
            txt = normalize_text(row.get(text_col, ""))
            if not txt or len(txt) < 20:
                continue

            lower = txt.lower()
            if any(k in lower for k in [
                "ceo", "invoice", "wire transfer", "payment",
                "supplier", "vendor", "accounting", "bill", "billing"
            ]):
                label = "impersonation"
            else:
                label = "phishing"

            samples.append({
                "text": txt,
                "label_raw": label,
                "source_file": csv_path.name,
            })
            if len(samples) >= max_samples:
                break

        added = len(samples) - start_count
        print(f"[INFO] {csv_path.name}: added {added} phishing/impersonation rows (total so far {len(samples)})")

        if len(samples) >= max_samples:
            break

    print(f"[INFO] phishing_11_corpora total: {len(samples)} rows")
    return samples


# --------------------------------------------------------------------------------------
# SOURCE 3: FRAUDULENT EMAILS (single big TXT -> split into pseudo-emails)
# --------------------------------------------------------------------------------------

def load_fraudulent_emails(root: Path, max_samples=50000):
    """
    Folder: data_raw/fraudulent_emails
    File: fradulent_emails.txt (note the spelling)

    We split on blank lines to approximate individual emails.
    Heuristic:
      - If text mentions invoice/payment/bank/etc. -> impersonation
      - Else -> fraud
    """
    samples = []
    if not root.exists():
        print("[WARN] fraudulent_emails folder not found.")
        return samples

    txt_files = list(root.glob("*.txt"))
    if not txt_files:
        print("[WARN] No .txt files found in fraudulent_emails.")
        return samples

    for txt_path in txt_files:
        try:
            raw = txt_path.read_text(errors="ignore")
        except Exception as e:
            print(f"[WARN] Failed to read {txt_path.name}: {e}")
            continue

        chunks = re.split(r"\n\s*\n", raw)
        start_count = len(samples)
        for chunk in chunks:
            chunk = normalize_text(chunk)
            if len(chunk) < 50:
                continue

            lower = chunk.lower()
            if any(k in lower for k in [
                "invoice", "payment", "account", "bank",
                "transfer", "swift", "iban", "wire", "routing number"
            ]):
                label = "impersonation"
            else:
                label = "fraud"

            samples.append({
                "text": chunk,
                "label_raw": label,
                "source_file": txt_path.name,
            })

            if len(samples) >= max_samples:
                break

        added = len(samples) - start_count
        print(f"[INFO] {txt_path.name}: added {added} fraud/impersonation rows (total so far {len(samples)})")

        if len(samples) >= max_samples:
            break

    print(f"[INFO] fraudulent_emails total: {len(samples)} rows")
    return samples


# --------------------------------------------------------------------------------------
# SOURCE 4: COMPLAINTS CSV (identity_theft + fraud)
# --------------------------------------------------------------------------------------

def load_complaints(root: Path, max_samples=50000):
    """
    Load complaints from complaints.csv or complaints.csv.zip in data_raw/.

    Heuristic:
      - If text mentions identity theft -> identity_theft
      - Else if it mentions fraud/scam/unauthorized/etc. -> fraud
      - Otherwise ignore (we don't want to pollute labels).
    """
    samples = []

    csv_path = root / "complaints.csv"
    zip_path = root / "complaints.csv.zip"

    if csv_path.exists():
        src = csv_path
        compression = None
    elif zip_path.exists():
        src = zip_path
        compression = "zip"
    else:
        print("[INFO] complaints.csv / complaints.csv.zip not found, skipping complaints dataset.")
        return samples

    try:
        df = pd.read_csv(src, compression=compression)
    except Exception as e:
        print(f"[WARN] Failed to read complaints file {src.name}: {e}")
        return samples

    text_col = choose_text_column(df)
    if text_col is None:
        print(f"[WARN] No obvious text column in {src.name}, skipping complaints.")
        return samples

    count = 0
    for _, row in df.iterrows():
        txt = normalize_text(row.get(text_col, ""))
        if len(txt) < 30:
            continue

        lower = txt.lower()
        if any(k in lower for k in ["identity theft", "id theft", "stolen identity"]):
            label = "identity_theft"
        elif any(k in lower for k in [
            "fraud", "scam", "unauthorized", "unauthorised",
            "chargeback", "dispute", "account takeover", "account taken over"
        ]):
            label = "fraud"
        else:
            continue

        samples.append({
            "text": txt,
            "label_raw": label,
            "source_file": src.name,
        })
        count += 1
        if count >= max_samples:
            break

    print(f"[INFO] complaints dataset: loaded {len(samples)} identity_theft/fraud rows from {src.name}")
    return samples


# --------------------------------------------------------------------------------------
# SOURCE 5: ENRON (benign corporate emails)
# --------------------------------------------------------------------------------------

def _maybe_extract_enron_tar(root: Path):
    """
    If an Enron tarball is present and no extracted maildir exists,
    extract it under root. Idempotent: does nothing if maildir already exists.
    """
    maildir = root / "maildir"
    if maildir.exists():
        return

    tar_candidates = list(root.glob("*.tar")) + list(root.glob("*.tar.gz")) + list(root.glob("*.tgz"))
    if not tar_candidates:
        print("[INFO] No Enron tarball found to extract.")
        return

    tar_path = tar_candidates[0]
    try:
        print(f"[INFO] Extracting Enron tarball {tar_path.name} (this may take a while)...")
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(root)
        print("[OK] Enron tarball extracted.")
    except Exception as e:
        print(f"[WARN] Failed to extract Enron tarball {tar_path.name}: {e}")


def load_enron_ham(root: Path, max_samples=5000):
    """
    Load benign Enron emails from extracted maildir under data_raw/enron/.

    We accept:
      - .txt / .eml files
      - extensionless files (typical Enron maildir)
    and skip .html/.htm.
    """
    samples = []
    if not root.exists():
        print("[WARN] enron folder not found.")
        return samples

    _maybe_extract_enron_tar(root)

    mail_count = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix in {".html", ".htm"}:
            continue

        # Accept .txt, .eml, or extensionless
        if suffix not in {".txt", ".eml", "", "."}:
            continue

        try:
            txt = path.read_text(errors="ignore")
        except Exception:
            continue

        txt = normalize_text(txt)
        if len(txt) < 20:
            continue

        samples.append({
            "text": txt,
            "label_raw": "benign",
            "source_file": str(path.relative_to(root)),
        })
        mail_count += 1
        if mail_count >= max_samples:
            break

    print(f"[INFO] enron_email total: {len(samples)} rows")
    return samples


# --------------------------------------------------------------------------------------
# Build supervised corpus
# --------------------------------------------------------------------------------------

def main():
    all_rows = []

    # 1) SMS -> benign + identity_theft
    sms_rows = load_sms_spam()
    for r in sms_rows:
        txt = r["text"]
        lower = txt.lower()
        if r["label_raw"] == "spam" and any(
            k in lower for k in ["account", "bank", "pin", "login", "verify", "password"]
        ):
            all_rows.append({
                "text": txt,
                "label": "identity_theft",
                "source": "sms_spam_collection",
            })
        elif r["label_raw"] == "ham":
            all_rows.append({
                "text": txt,
                "label": "benign",
                "source": "sms_spam_collection",
            })

    # 2) Phishing 11 CSVs -> phishing + impersonation
    phish11_root = RAW_DIR / "phishing_11_corpora"
    phishing_11_rows = load_phishing_11_csv(phish11_root)
    for r in phishing_11_rows:
        all_rows.append({
            "text": r["text"],
            "label": r["label_raw"],   # phishing or impersonation
            "source": f"phishing_11_corpora:{r['source_file']}",
        })

    # 3) Fraudulent emails -> fraud + impersonation
    fraud_root = RAW_DIR / "fraudulent_emails"
    fraud_rows = load_fraudulent_emails(fraud_root)
    for r in fraud_rows:
        all_rows.append({
            "text": r["text"],
            "label": r["label_raw"],   # fraud or impersonation
            "source": f"fraudulent_email_corpus:{r['source_file']}",
        })

    # 4) Complaints -> identity_theft + fraud
    complaints_rows = load_complaints(RAW_DIR)
    for r in complaints_rows:
        all_rows.append({
            "text": r["text"],
            "label": r["label_raw"],   # identity_theft or fraud
            "source": f"complaints:{r['source_file']}",
        })

    # 5) Enron -> benign emails
    enron_root = RAW_DIR / "enron"
    enron_rows = load_enron_ham(enron_root)
    for r in enron_rows:
        all_rows.append({
            "text": r["text"],
            "label": "benign",
            "source": f"enron_email:{r['source_file']}",
        })

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("No data loaded at all. Check your raw folders under data_raw/.")

    print("\n[INFO] Raw combined label counts:")
    print(df["label"].value_counts())

    # Balance/downsample to thesis TARGET_COUNTS
    final_frames = []
    for label, target_n in TARGET_COUNTS.items():
        subset = df[df["label"] == label]
        if len(subset) == 0:
            print(f"[ERROR] No samples found for label '{label}'")
            continue
        if len(subset) >= target_n:
            subset_bal = subset.sample(target_n, random_state=42)
        else:
            print(f"[WARN] Only {len(subset)} samples for '{label}', target was {target_n}")
            subset_bal = subset
        final_frames.append(subset_bal)

    if not final_frames:
        raise RuntimeError("No labels had any samples; cannot build supervised corpus.")

    df_final = pd.concat(final_frames, ignore_index=True)
    df_final["id"] = range(1, len(df_final) + 1)
    df_final = df_final[["id", "text", "label", "source"]]

    print("\n[INFO] Final supervised corpus counts:")
    print(df_final["label"].value_counts())

    df_final.to_csv(OUT_PATH, index=False)
    print(f"[OK] Saved supervised corpus to {OUT_PATH}")

if __name__ == "__main__":
    main()
