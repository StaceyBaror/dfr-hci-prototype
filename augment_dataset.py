from pathlib import Path
import random
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_IN = BASE / "data" / "samples" / "samples.csv"
DATA_OUT = BASE / "data" / "samples" / "samples_augmented.csv"

AUG_PER_SAMPLE = 40  # how many new variants per original row


def perturb_text(text: str, label: str) -> str:
    """Simple, safe text augmentation with label-specific flavour."""
    text = text.strip()

    phishing_phrases = [
        "please verify your account immediately",
        "your account will be suspended",
        "click the link below to avoid service interruption",
        "urgent security alert",
        "we detected unusual login activity",
    ]

    benign_phrases = [
        "please let me know if you have any questions.",
        "thank you for your time.",
        "looking forward to your response.",
        "this is for your information only.",
        "let us know if you need any further assistance.",
    ]

    # Add label-specific boilerplate
    if label.lower() == "phishing":
        extra = random.choice(phishing_phrases)
    else:
        extra = random.choice(benign_phrases)

    # Mild corruption: random typos in a few characters
    chars = list(text)
    for i in range(len(chars)):
        if random.random() < 0.03 and chars[i].isalpha():
            # introduce a typo
            chars[i] = chr(ord('a') + random.randint(0, 25))

    noisy = "".join(chars)

    # Occasionally add punctuation / emojis
    tail = ""
    if random.random() < 0.3:
        tail += " !!!"
    if random.random() < 0.3:
        tail += " 😊"

    return f"{noisy} {extra}{tail}"


def main():
    if not DATA_IN.exists():
        raise SystemExit(f"Input dataset not found at {DATA_IN}")

    df = pd.read_csv(DATA_IN)
    if "text" not in df.columns or "label" not in df.columns:
        raise SystemExit("Expected columns 'text' and 'label' in samples.csv")

    print(f"Loaded {len(df)} rows from {DATA_IN}")

    rows = []

    for _, row in df.iterrows():
        base_text = str(row["text"])
        label = str(row["label"])

        # keep original
        rows.append({"text": base_text, "label": label})

        # generate augmented variants
        for _ in range(AUG_PER_SAMPLE):
            aug_text = perturb_text(base_text, label)
            rows.append({"text": aug_text, "label": label})

    df_aug = pd.DataFrame(rows)
    df_aug = df_aug.sample(frac=1, random_state=42).reset_index(drop=True)

    # backup original
    backup = DATA_IN.with_suffix(".backup.csv")
    if not backup.exists():
        DATA_IN.replace(backup)
        print(f"Original dataset backed up to {backup}")
    else:
        print(f"Backup already exists at {backup}, not overwriting.")

    # write new main samples.csv
    df_aug.to_csv(DATA_IN, index=False, encoding="utf-8")
    DATA_OUT.write_text(df_aug.to_csv(index=False), encoding="utf-8")

    phishing_count = (df_aug["label"].str.lower() == "phishing").sum()
    legit_count = len(df_aug) - phishing_count

    print(f"Augmented dataset saved → {DATA_IN}")
    print(f"Total rows: {len(df_aug)} (phishing={phishing_count}, legitimate={legit_count})")


if __name__ == "__main__":
    main()
