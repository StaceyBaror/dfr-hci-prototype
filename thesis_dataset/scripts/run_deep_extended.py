# thesis_dataset/scripts/run_deep_extended.py

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    brier_score_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout,
    Bidirectional,
    LSTM,
    Attention,
)

# -------------------------------------------------------------------
# Paths and basic config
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

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# -------------------------------------------------------------------
# Utility: ECE (Expected Calibration Error)
# -------------------------------------------------------------------

def compute_ece(y_true_int, proba, n_bins=10):
    """
    Simple Expected Calibration Error (ECE) over max predicted probability.

    y_true_int: shape (n,), integer labels
    proba: shape (n, C), predicted probabilities
    """
    confidences = np.max(proba, axis=1)
    predictions = np.argmax(proba, axis=1)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_int)

    for i in range(n_bins):
        start = bin_edges[i]
        end = bin_edges[i + 1]
        mask = (confidences > start) & (confidences <= end)
        if not np.any(mask):
            continue

        bin_conf = confidences[mask].mean()
        bin_acc = (predictions[mask] == y_true_int[mask]).mean()
        ece += np.abs(bin_acc - bin_conf) * (mask.sum() / n)

    return float(ece)


# -------------------------------------------------------------------
# Utility: simple perturbation for robustness
# -------------------------------------------------------------------

def perturb_text(s: str, prob_char=0.05):
    """
    Very simple char-level noise:
    - randomly drops or swaps characters with small probability
    """
    if not isinstance(s, str):
        s = str(s)

    chars = list(s)
    i = 0
    while i < len(chars):
        if np.random.rand() < prob_char:
            op = np.random.choice(["drop", "swap"])
            if op == "drop":
                del chars[i]
                continue
            elif op == "swap" and i < len(chars) - 1:
                chars[i], chars[i + 1] = chars[i + 1], chars[i]
                i += 2
                continue
        i += 1
    return "".join(chars)


def perturb_corpus(texts, prob_char=0.05):
    return [perturb_text(t, prob_char=prob_char) for t in texts]


# -------------------------------------------------------------------
# Data loading and preprocessing
# -------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("supervised_corpus.csv must have 'text' and 'label' columns.")
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()
    return texts, labels


def prepare_splits(texts, labels):
    le = LabelEncoder()
    y_int = le.fit_transform(labels)
    num_classes = len(le.classes_)

    X_train_texts, X_test_texts, y_train_int, y_test_int = train_test_split(
        texts,
        y_int,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_int,
    )

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_texts)

    def texts_to_seqs(xs):
        seqs = tokenizer.texts_to_sequences(xs)
        return pad_sequences(
            seqs,
            maxlen=MAX_LEN,
            padding="post",
            truncating="post",
        )

    X_train = texts_to_seqs(X_train_texts)
    X_test = texts_to_seqs(X_test_texts)

    y_train = to_categorical(y_train_int, num_classes=num_classes)
    y_test = to_categorical(y_test_int, num_classes=num_classes)

    return (
        tokenizer,
        le,
        X_train,
        X_test,
        y_train,
        y_test,
        y_train_int,
        y_test_int,
        X_train_texts,
        X_test_texts,
    )


# -------------------------------------------------------------------
# Models
# -------------------------------------------------------------------

def build_cnn_model(vocab_size, num_classes):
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


def build_bilstm_attention_model(vocab_size, num_classes):
    inputs = Input(shape=(MAX_LEN,))
    x = Embedding(
        input_dim=min(vocab_size, MAX_WORDS) + 1,
        output_dim=EMBED_DIM,
        input_length=MAX_LEN,
    )(inputs)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    attn = Attention()([x, x])  # self-attention
    x = GlobalMaxPooling1D()(attn)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------
# Evaluation helpers
# -------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test, y_test_int, label_encoder):
    proba = model.predict(X_test, batch_size=64, verbose=0)
    y_pred_int = np.argmax(proba, axis=1)

    classes = list(label_encoder.classes_)

    report_dict = classification_report(
        y_test_int,
        y_pred_int,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    conf_mat = confusion_matrix(y_test_int, y_pred_int)

    acc = float((y_pred_int == y_test_int).mean())
    macro_f1 = float(report_dict["macro avg"]["f1-score"])

    try:
        roc_micro = float(
            roc_auc_score(y_test, proba, average="micro", multi_class="ovr")
        )
    except ValueError:
        roc_micro = float("nan")

    # Multiclass Brier score: mean of per-class Brier scores
    brier_multiclass = []
    num_classes = proba.shape[1]
    for c in range(num_classes):
        y_true_c = (y_test_int == c).astype(float)
        brier_c = brier_score_loss(y_true_c, proba[:, c])
        brier_multiclass.append(brier_c)
    brier_mean = float(np.mean(brier_multiclass))

    ece = compute_ece(y_test_int, proba, n_bins=10)

    out = {
        "model": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "roc_auc_micro": roc_micro,
        "brier_mean": brier_mean,
        "ece": ece,
        "per_class": {
            cls: {
                "precision": report_dict[cls]["precision"],
                "recall": report_dict[cls]["recall"],
                "f1": report_dict[cls]["f1-score"],
                "support": report_dict[cls]["support"],
            }
            for cls in classes
        },
    }

    with open(OUT_DIR / f"deep_classification_report_{name}.json", "w") as f:
        json.dump(out, f, indent=2)

    conf_df = pd.DataFrame(conf_mat, index=classes, columns=classes)
    conf_df.to_csv(OUT_DIR / f"deep_confusion_matrix_{name}.csv")

    print(f"\n=== {name.upper()} ===")
    print(f"accuracy={acc:.3f}, macro F1={macro_f1:.3f}, ROC-AUC_micro={roc_micro:.3f}")
    print(f"Brier (mean over classes)={brier_mean:.3f}, ECE={ece:.3f}")
    print("\nPer-class metrics:")
    for cls in classes:
        m = out["per_class"][cls]
        print(
            f"  {cls:15s} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})"
        )

    return proba, y_pred_int, out


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    print(f"[INFO] Loading data from {DATA_PATH}")
    texts, labels = load_data()
    (
        tokenizer,
        le,
        X_train,
        X_test,
        y_train,
        y_test,
        y_train_int,
        y_test_int,
        X_train_texts,
        X_test_texts,
    ) = prepare_splits(texts, labels)

    vocab_size = min(len(tokenizer.word_index) + 1, MAX_WORDS)
    num_classes = len(le.classes_)
    print(f"[INFO] Vocab size={vocab_size}, num_classes={num_classes}")

    # ---------------- CNN ----------------
    print("\n=== CNN MODEL ===")
    cnn = build_cnn_model(vocab_size, num_classes)
    t0 = time.time()
    cnn.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        verbose=2,
    )
    train_time_cnn = time.time() - t0

    t0 = time.time()
    proba_cnn, y_pred_cnn, res_cnn = evaluate_model(
        "cnn", cnn, X_test, y_test, y_test_int, le
    )
    infer_time_cnn = time.time() - t0
    print(f"[cnn] train_time={train_time_cnn:.2f}s, infer_time={infer_time_cnn:.2f}s")

    # ---------------- BiLSTM+Attention ----------------
    print("\n=== BiLSTM-ATTENTION MODEL ===")
    bilstm = build_bilstm_attention_model(vocab_size, num_classes)
    t0 = time.time()
    bilstm.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.1,
        verbose=2,
    )
    train_time_bi = time.time() - t0

    t0 = time.time()
    proba_bi, y_pred_bi, res_bi = evaluate_model(
        "bilstm_attention", bilstm, X_test, y_test, y_test_int, le
    )
    infer_time_bi = time.time() - t0
    print(
        f"[bilstm_attention] train_time={train_time_bi:.2f}s, "
        f"infer_time={infer_time_bi:.2f}s"
    )

    # ---------------- Ensemble (CNN + BiLSTM) ----------------
    print("\n=== ENSEMBLE (CNN + BiLSTM) ===")
    proba_ens = (proba_cnn + proba_bi) / 2.0
    y_pred_ens = np.argmax(proba_ens, axis=1)

    classes = list(le.classes_)
    report_ens = classification_report(
        y_test_int,
        y_pred_ens,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    conf_ens = confusion_matrix(y_test_int, y_pred_ens)

    acc_ens = float((y_pred_ens == y_test_int).mean())
    macro_f1_ens = float(report_ens["macro avg"]["f1-score"])
    try:
        roc_micro_ens = float(
            roc_auc_score(y_test, proba_ens, average="micro", multi_class="ovr")
        )
    except ValueError:
        roc_micro_ens = float("nan")

    brier_multiclass_ens = []
    for c in range(num_classes):
        y_true_c = (y_test_int == c).astype(float)
        brier_c = brier_score_loss(y_true_c, proba_ens[:, c])
        brier_multiclass_ens.append(brier_c)
    brier_mean_ens = float(np.mean(brier_multiclass_ens))
    ece_ens = compute_ece(y_test_int, proba_ens, n_bins=10)

    out_ens = {
        "model": "ensemble",
        "accuracy": acc_ens,
        "macro_f1": macro_f1_ens,
        "roc_auc_micro": roc_micro_ens,
        "brier_mean": brier_mean_ens,
        "ece": ece_ens,
        "per_class": {
            cls: {
                "precision": report_ens[cls]["precision"],
                "recall": report_ens[cls]["recall"],
                "f1": report_ens[cls]["f1-score"],
                "support": report_ens[cls]["support"],
            }
            for cls in classes
        },
    }

    with open(OUT_DIR / "deep_classification_report_ensemble.json", "w") as f:
        json.dump(out_ens, f, indent=2)

    conf_df_ens = pd.DataFrame(conf_ens, index=classes, columns=classes)
    conf_df_ens.to_csv(OUT_DIR / "deep_confusion_matrix_ensemble.csv")

    print(
        f"\n[ENSEMBLE] acc={acc_ens:.3f}, macro F1={macro_f1_ens:.3f}, "
        f"ROC-AUC_micro={roc_micro_ens:.3f}"
    )
    print(f"[ENSEMBLE] Brier_mean={brier_mean_ens:.3f}, ECE={ece_ens:.3f}")
    print("\nPer-class metrics (ensemble):")
    for cls in classes:
        m = out_ens["per_class"][cls]
        print(
            f"  {cls:15s} P={m['precision']:.3f} "
            f"R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})"
        )

    # ---------------- Robustness: perturb test texts ----------------
    print("\n=== ROBUSTNESS (deep models) ===")
    pert_texts = perturb_corpus(X_test_texts, prob_char=0.05)

    pert_seqs = tokenizer.texts_to_sequences(pert_texts)
    X_test_pert = pad_sequences(
        pert_seqs,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
    )

    results_robust = {}

    for name, model, proba_orig in [
        ("cnn", cnn, proba_cnn),
        ("bilstm_attention", bilstm, proba_bi),
    ]:
        proba_pert = model.predict(X_test_pert, batch_size=64, verbose=0)
        y_pred_orig = np.argmax(proba_orig, axis=1)
        y_pred_pert = np.argmax(proba_pert, axis=1)

        rep_orig = classification_report(
            y_test_int, y_pred_orig, output_dict=True, zero_division=0
        )
        rep_pert = classification_report(
            y_test_int, y_pred_pert, output_dict=True, zero_division=0
        )

        macro_f1_orig = float(rep_orig["macro avg"]["f1-score"])
        macro_f1_pert = float(rep_pert["macro avg"]["f1-score"])

        try:
            auc_orig = float(
                roc_auc_score(y_test, proba_orig, average="micro", multi_class="ovr")
            )
            auc_pert = float(
                roc_auc_score(y_test, proba_pert, average="micro", multi_class="ovr")
            )
        except ValueError:
            auc_orig = float("nan")
            auc_pert = float("nan")

        results_robust[name] = {
            "macro_f1_orig": macro_f1_orig,
            "macro_f1_pert": macro_f1_pert,
            "delta_macro_f1": macro_f1_pert - macro_f1_orig,
            "auc_micro_orig": auc_orig,
            "auc_micro_pert": auc_pert,
            "delta_auc_micro": auc_pert - auc_orig,
        }

        print(
            f"[ROBUST] {name}: F1_orig={macro_f1_orig:.3f}, "
            f"F1_pert={macro_f1_pert:.3f}, ΔF1={macro_f1_pert - macro_f1_orig:.3f}; "
            f"AUC_orig={auc_orig:.3f}, AUC_pert={auc_pert:.3f}, "
            f"ΔAUC={auc_pert - auc_orig:.3f}"
        )

    # Ensemble robustness
    proba_ens_pert = (
        cnn.predict(X_test_pert, batch_size=64, verbose=0)
        + bilstm.predict(X_test_pert, batch_size=64, verbose=0)
    ) / 2.0
    y_pred_ens_orig = np.argmax(proba_ens, axis=1)
    y_pred_ens_pert = np.argmax(proba_ens_pert, axis=1)

    rep_ens_orig = classification_report(
        y_test_int, y_pred_ens_orig, output_dict=True, zero_division=0
    )
    rep_ens_pert = classification_report(
        y_test_int, y_pred_ens_pert, output_dict=True, zero_division=0
    )

    macro_f1_ens_orig = float(rep_ens_orig["macro avg"]["f1-score"])
    macro_f1_ens_pert = float(rep_ens_pert["macro avg"]["f1-score"])

    try:
        auc_ens_orig = float(
            roc_auc_score(y_test, proba_ens, average="micro", multi_class="ovr")
        )
        auc_ens_pert = float(
            roc_auc_score(y_test, proba_ens_pert, average="micro", multi_class="ovr")
        )
    except ValueError:
        auc_ens_orig = float("nan")
        auc_ens_pert = float("nan")

    results_robust["ensemble"] = {
        "macro_f1_orig": macro_f1_ens_orig,
        "macro_f1_pert": macro_f1_ens_pert,
        "delta_macro_f1": macro_f1_ens_pert - macro_f1_ens_orig,
        "auc_micro_orig": auc_ens_orig,
        "auc_micro_pert": auc_ens_pert,
        "delta_auc_micro": auc_ens_pert - auc_ens_orig,
    }

    print(
        f"[ROBUST] ensemble: F1_orig={macro_f1_ens_orig:.3f}, "
        f"F1_pert={macro_f1_ens_pert:.3f}, ΔF1={macro_f1_ens_pert - macro_f1_ens_orig:.3f}; "
        f"AUC_orig={auc_ens_orig:.3f}, AUC_pert={auc_ens_pert:.3f}, "
        f"ΔAUC={auc_ens_pert - auc_ens_orig:.3f}"
    )

    with open(OUT_DIR / "deep_robustness_results.json", "w") as f:
        json.dump(results_robust, f, indent=2)

    print("\n[OK] Deep model evaluation, robustness, and calibration complete.")
    print(f"[OK] Results saved under: {OUT_DIR}")


if __name__ == "__main__":
    main()
