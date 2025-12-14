# thesis_dataset/scripts/run_cross_corpus.py

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# IMPORTANT: use tensorflow.keras, not keras.*
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------------------------------------------
# Paths & config
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"
OUT_DIR = BASE_DIR / "eval"
OUT_DIR.mkdir(exist_ok=True, parents=True)

MAX_WORDS = 20000
MAX_LEN = 200
EMBED_DIM = 128
BATCH_SIZE = 64
EPOCHS = 5
RANDOM_STATE = 42


# -------------------------------------------------------------------
# Helpers: source grouping
# -------------------------------------------------------------------

def is_complaints_source(src: str) -> bool:
    """Heuristic: identify rows coming from the complaints dataset."""
    if not isinstance(src, str):
        return False
    s = src.lower()
    prefixes = ("complaints", "consumer_complaints", "complaints_dataset")
    return any(s.startswith(p) for p in prefixes)


def is_enron_source(src: str) -> bool:
    """Heuristic: identify rows coming from the Enron corpus."""
    if not isinstance(src, str):
        return False
    s = src.lower()
    # In build_supervised_corpus we used "enron_email:..."
    return s.startswith("enron_email")


# -------------------------------------------------------------------
# Model builder (CNN)
# -------------------------------------------------------------------

def build_cnn_model(vocab_size: int, num_classes: int) -> Sequential:
    model = Sequential()
    model.add(
        Embedding(
            input_dim=min(vocab_size, MAX_WORDS) + 1,
            output_dim=EMBED_DIM,
            input_length=MAX_LEN,
        )
    )
    model.add(Conv1D(128, 5, activation="relu"))
    model.add(GlobalMaxPooling1D())
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------
# Training + evaluation helpers
# -------------------------------------------------------------------

def run_logreg(
    exp_name: str,
    X_train_texts,
    y_train_labels,
    X_test_texts,
    y_test_labels,
):
    print(f"\n=== {exp_name} – LOGREG (TF-IDF) ===")

    # Label encoder on train only
    le = LabelEncoder()
    le.fit(y_train_labels)

    # Remove test labels unseen in train
    train_label_set = set(le.classes_)
    mask_test = [lbl in train_label_set for lbl in y_test_labels]

    if not any(mask_test):
        print(f"[WARN] {exp_name} – after dropping unseen labels, no test rows remain for LOGREG. Skipping.")
        return None

    if not all(mask_test):
        dropped = sorted({lbl for lbl, m in zip(y_test_labels, mask_test) if not m})
        print(f"[WARN] Test labels {dropped} not seen in train; dropping those rows from test.")

    y_test_labels = [lbl for lbl, m in zip(y_test_labels, mask_test) if m]
    X_test_texts = [txt for txt, m in zip(X_test_texts, mask_test) if m]

    y_train_int = le.transform(y_train_labels)
    y_test_int = le.transform(y_test_labels)
    classes = list(le.classes_)
    num_classes = len(classes)
    label_indices = list(range(num_classes))

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,
        max_features=50000,
    )
    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)

    clf = LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        n_jobs=-1,
    )

    t0 = time.time()
    clf.fit(X_train, y_train_int)
    train_time = time.time() - t0

    t0 = time.time()
    proba = clf.predict_proba(X_test)
    y_pred_int = np.argmax(proba, axis=1)
    infer_time = time.time() - t0

    # Use explicit labels to avoid "4 classes vs 5 target_names" error
    report = classification_report(
        y_test_int,
        y_pred_int,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    acc = (y_pred_int == y_test_int).mean()
    macro_f1 = report["macro avg"]["f1-score"]

    try:
        y_test_oh = np.eye(num_classes)[y_test_int]
        auc_micro = roc_auc_score(y_test_oh, proba, average="micro", multi_class="ovr")
    except ValueError:
        auc_micro = float("nan")

    conf = confusion_matrix(y_test_int, y_pred_int, labels=label_indices)

    results = {
        "experiment": exp_name,
        "model": "logreg_tfidf",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "roc_auc_micro": float(auc_micro),
        "train_time_sec": float(train_time),
        "infer_time_sec": float(infer_time),
        "per_class": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in classes
        },
        "classes": classes,
    }

    with open(OUT_DIR / f"cross_corpus_{exp_name}_logreg.json", "w") as f:
        json.dump(results, f, indent=2)

    conf_df = pd.DataFrame(conf, index=classes, columns=classes)
    conf_df.to_csv(OUT_DIR / f"cross_corpus_{exp_name}_logreg_confusion.csv")

    print(f"accuracy={acc:.3f}, macro F1={macro_f1:.3f}, ROC-AUC_micro={auc_micro:.3f}")
    return results


def run_cnn(
    exp_name: str,
    X_train_texts,
    y_train_labels,
    X_test_texts,
    y_test_labels,
):
    print(f"\n=== {exp_name} – CNN (deep) ===")

    # Label encoder on train only
    le = LabelEncoder()
    le.fit(y_train_labels)

    # Remove test labels unseen in train
    train_label_set = set(le.classes_)
    mask_test = [lbl in train_label_set for lbl in y_test_labels]

    if not any(mask_test):
        print(f"[WARN] {exp_name} – after dropping unseen labels, no test rows remain for CNN. Skipping.")
        return None

    if not all(mask_test):
        dropped = sorted({lbl for lbl, m in zip(y_test_labels, mask_test) if not m})
        print(f"[WARN] Test labels {dropped} not seen in train; dropping those rows from test.")

    y_test_labels = [lbl for lbl, m in zip(y_test_labels, mask_test) if m]
    X_test_texts = [txt for txt, m in zip(X_test_texts, mask_test) if m]

    y_train_int = le.transform(y_train_labels)
    y_test_int = le.transform(y_test_labels)
    classes = list(le.classes_)
    num_classes = len(classes)
    label_indices = list(range(num_classes))

    # Tokenizer on train only
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_texts)

    def texts_to_seq(xs):
        seqs = tokenizer.texts_to_sequences(xs)
        return pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    X_train = texts_to_seq(X_train_texts)
    X_test = texts_to_seq(X_test_texts)

    y_train = to_categorical(y_train_int, num_classes=num_classes)
    y_test = to_categorical(y_test_int, num_classes=num_classes)

    vocab_size = min(len(tokenizer.word_index) + 1, MAX_WORDS)
    model = build_cnn_model(vocab_size, num_classes)

    t0 = time.time()
    model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        verbose=2,
    )
    train_time = time.time() - t0

    t0 = time.time()
    proba = model.predict(X_test, batch_size=64, verbose=0)
    y_pred_int = np.argmax(proba, axis=1)
    infer_time = time.time() - t0

    # Explicit labels again to avoid mismatch
    report = classification_report(
        y_test_int,
        y_pred_int,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    acc = (y_pred_int == y_test_int).mean()
    macro_f1 = report["macro avg"]["f1-score"]

    try:
        auc_micro = roc_auc_score(y_test, proba, average="micro", multi_class="ovr")
    except ValueError:
        auc_micro = float("nan")

    conf = confusion_matrix(y_test_int, y_pred_int, labels=label_indices)

    results = {
        "experiment": exp_name,
        "model": "cnn",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "roc_auc_micro": float(auc_micro),
        "train_time_sec": float(train_time),
        "infer_time_sec": float(infer_time),
        "per_class": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in classes
        },
        "classes": classes,
    }

    with open(OUT_DIR / f"cross_corpus_{exp_name}_cnn.json", "w") as f:
        json.dump(results, f, indent=2)

    conf_df = pd.DataFrame(conf, index=classes, columns=classes)
    conf_df.to_csv(OUT_DIR / f"cross_corpus_{exp_name}_cnn_confusion.csv")

    print(f"accuracy={acc:.3f}, macro F1={macro_f1:.3f}, ROC-AUC_micro={auc_micro:.3f}")
    return results


# -------------------------------------------------------------------
# Main: define CC1, CC2 and run
# -------------------------------------------------------------------

def main():
    df = pd.read_csv(DATA_PATH)
    if "text" not in df.columns or "label" not in df.columns or "source" not in df.columns:
        raise ValueError("supervised_corpus.csv must have 'text', 'label', and 'source' columns.")

    df["source_str"] = df["source"].astype(str)

    # ---- CC1: train on everything except complaints, test on complaints only
    mask_cc1_test = df["source_str"].apply(is_complaints_source)
    mask_cc1_train = ~mask_cc1_test

    df_cc1_train = df[mask_cc1_train].reset_index(drop=True)
    df_cc1_test = df[mask_cc1_test].reset_index(drop=True)

    print(f"[CC1] Train size={len(df_cc1_train)}, Test size={len(df_cc1_test)}")

    X_train_texts_cc1 = df_cc1_train["text"].astype(str).tolist()
    y_train_cc1 = df_cc1_train["label"].astype(str).tolist()
    X_test_texts_cc1 = df_cc1_test["text"].astype(str).tolist()
    y_test_cc1 = df_cc1_test["label"].astype(str).tolist()

    if len(df_cc1_test) > 0:
        run_logreg(
            "CC1_train_no_complaints_test_complaints",
            X_train_texts_cc1,
            y_train_cc1,
            X_test_texts_cc1,
            y_test_cc1,
        )
        run_cnn(
            "CC1_train_no_complaints_test_complaints",
            X_train_texts_cc1,
            y_train_cc1,
            X_test_texts_cc1,
            y_test_cc1,
        )
    else:
        print("[WARN] CC1: No complaints rows found in dataset; skipping CC1.")

    # ---- CC2: train on everything except Enron, test on Enron only
    mask_cc2_test = df["source_str"].apply(is_enron_source)
    mask_cc2_train = ~mask_cc2_test

    df_cc2_train = df[mask_cc2_train].reset_index(drop=True)
    df_cc2_test = df[mask_cc2_test].reset_index(drop=True)

    print(f"\n[CC2] Train size={len(df_cc2_train)}, Test size={len(df_cc2_test)}")

    X_train_texts_cc2 = df_cc2_train["text"].astype(str).tolist()
    y_train_cc2 = df_cc2_train["label"].astype(str).tolist()
    X_test_texts_cc2 = df_cc2_test["text"].astype(str).tolist()
    y_test_cc2 = df_cc2_test["label"].astype(str).tolist()

    if len(df_cc2_test) > 0:
        run_logreg(
            "CC2_train_no_enron_test_enron",
            X_train_texts_cc2,
            y_train_cc2,
            X_test_texts_cc2,
            y_test_cc2,
        )
        run_cnn(
            "CC2_train_no_enron_test_enron",
            X_train_texts_cc2,
            y_train_cc2,
            X_test_texts_cc2,
            y_test_cc2,
        )
    else:
        print("[WARN] CC2: No Enron rows found in dataset; skipping CC2.")

    print("\n[OK] Cross-corpus experiments complete. Results saved under", OUT_DIR)


if __name__ == "__main__":
    main()
