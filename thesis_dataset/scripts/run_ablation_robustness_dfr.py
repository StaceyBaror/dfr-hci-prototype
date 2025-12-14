"""
run_ablation_robustness_dfr.py

Experiments on the supervised_corpus.csv:
- Baseline Logistic Regression + TF-IDF
- Ablation: micro / macro / semantic / combined feature sets (all with LR)
- Robustness: perturb test texts and measure degradation
- DFR-like metrics: provenance completeness, latency, replay determinism

Run:
    (venv) cd thesis_dataset/scripts
    (venv) python run_ablation_robustness_dfr.py
"""

import time
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

# If you want semantic embeddings (SBERT), uncomment and install sentence-transformers:
# from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"
OUT_DIR = BASE_DIR / "data_processed"
OUT_DIR.mkdir(exist_ok=True, parents=True)


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def load_dataset() -> Tuple[pd.Series, pd.Series, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    if not {"text", "label", "source"}.issubset(df.columns):
        raise ValueError("supervised_corpus.csv must have columns: text, label, source")

    X = df["text"].astype(str)
    y = df["label"].astype(str)
    src = df["source"].astype(str)
    return X, y, src


def train_test(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def macro_metrics_from_report(report: Dict) -> Tuple[float, float, float]:
    """
    Extract macro avg precision, recall, F1 from sklearn classification_report(output_dict=True).
    """
    macro = report["macro avg"]
    return macro["precision"], macro["recall"], macro["f1-score"]


def compute_roc_auc(y_true, y_prob, labels):
    """
    Multi-class ROC-AUC (micro, one-vs-rest).
    """
    y_bin = label_binarize(y_true, classes=labels)
    return roc_auc_score(y_bin, y_prob, average="micro")


# -------------------------------------------------------------------
# Feature extractors for Ablation
# -------------------------------------------------------------------

def build_micro_vectorizer() -> TfidfVectorizer:
    # Character-level lexical features
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=5,
        max_features=50000,
    )


def build_macro_vectorizer() -> TfidfVectorizer:
    # Word-level contextual n-grams
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
    )


def build_combined_vectorizer() -> TfidfVectorizer:
    # Combined: word uni/bi + character 3–5-grams
    # Implemented as word-level here for simplicity
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=70000,
    )


def build_semantic_embeddings(X_train: pd.Series, X_test: pd.Series):
    """
    OPTIONAL: Semantic embeddings using a pre-trained SentenceTransformer.
    You must install: pip install sentence-transformers

    If you do not want to use this, you can comment out calls to this function
    and remove 'Semantic' from the ablation table.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb_train = model.encode(list(X_train), batch_size=64, show_progress_bar=True)
    emb_test = model.encode(list(X_test), batch_size=64, show_progress_bar=True)
    return emb_train, emb_test


def train_lr_with_features(
    X_train_vec,
    y_train,
    X_test_vec,
    y_test,
    labels,
    model_name: str,
    prefix: str,
):
    clf = LogisticRegression(
        max_iter=2000,
        n_jobs=-1,
        multi_class="auto",
        class_weight=None,
    )
    t0 = time.time()
    clf.fit(X_train_vec, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = clf.predict(X_test_vec)
    y_prob = clf.predict_proba(X_test_vec)
    infer_time = time.time() - t0

    report = classification_report(y_test, y_pred, labels=labels, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    macro_p, macro_r, macro_f1 = macro_metrics_from_report(report)
    roc_auc = compute_roc_auc(y_test, y_prob, labels)

    # Save metrics
    metrics_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "feature_set": prefix,
                "accuracy": report["accuracy"],
                "precision_macro": macro_p,
                "recall_macro": macro_r,
                "f1_macro": macro_f1,
                "roc_auc_micro": roc_auc,
                "train_time_sec": train_time,
                "infer_time_sec_total": infer_time,
                "infer_time_ms_per_sample": (infer_time / len(y_test)) * 1000.0,
            }
        ]
    )

    metrics_path = OUT_DIR / f"metrics_{prefix}.csv"
    cm_path = OUT_DIR / f"confusion_matrix_{prefix}.csv"
    report_path = OUT_DIR / f"classification_report_{prefix}.csv"

    metrics_df.to_csv(metrics_path, index=False)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(cm_path)
    pd.DataFrame(report).to_csv(report_path)

    print(f"\n[{prefix}] accuracy={report['accuracy']:.3f}, F1_macro={macro_f1:.3f}, ROC-AUC_micro={roc_auc:.3f}")
    print(f"[{prefix}] train_time={train_time:.2f}s, infer_time={infer_time:.2f}s")
    return clf, metrics_df, report, cm


# -------------------------------------------------------------------
# Robustness: simple text perturbations
# -------------------------------------------------------------------

def perturb_text(text: str) -> str:
    """
    Very simple perturbation:
    - randomly inserts a space inside each 5th word
    - randomly swaps two neighboring characters in some words

    Enough to test stability; not a sophisticated adversarial attack.
    """
    words = text.split()
    if len(words) < 3:
        return text

    # Insert extra spaces
    for i in range(0, len(words), 5):
        words[i] = words[i] + " "

    # Character swaps
    perturbed_words = []
    for w in words:
        if len(w) > 4 and np.random.rand() < 0.3:
            idx = np.random.randint(1, len(w) - 1)
            w_list = list(w)
            w_list[idx], w_list[idx + 1] = w_list[idx + 1], w_list[idx]
            perturbed_words.append("".join(w_list))
        else:
            perturbed_words.append(w)

    return " ".join(perturbed_words)


def evaluate_robustness(
    X_test,
    y_test,
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    labels,
    prefix: str = "robustness",
):
    print("\n[ROBUSTNESS] Generating perturbed test set...")
    X_test_perturbed = X_test.apply(perturb_text)

    X_test_vec_orig = vectorizer.transform(X_test)
    X_test_vec_pert = vectorizer.transform(X_test_perturbed)

    # Original predictions
    y_pred_orig = clf.predict(X_test_vec_orig)
    y_prob_orig = clf.predict_proba(X_test_vec_orig)
    report_orig = classification_report(y_test, y_pred_orig, labels=labels, output_dict=True)
    macro_p_o, macro_r_o, macro_f1_o = macro_metrics_from_report(report_orig)
    roc_auc_o = compute_roc_auc(y_test, y_prob_orig, labels)

    # Perturbed predictions
    y_pred_pert = clf.predict(X_test_vec_pert)
    y_prob_pert = clf.predict_proba(X_test_vec_pert)
    report_pert = classification_report(y_test, y_pred_pert, labels=labels, output_dict=True)
    macro_p_p, macro_r_p, macro_f1_p = macro_metrics_from_report(report_pert)
    roc_auc_p = compute_roc_auc(y_test, y_prob_pert, labels)

    delta_f1 = macro_f1_p - macro_f1_o
    delta_auc = roc_auc_p - roc_auc_o

    rob_df = pd.DataFrame(
        [
            {
                "macro_precision_orig": macro_p_o,
                "macro_recall_orig": macro_r_o,
                "macro_f1_orig": macro_f1_o,
                "roc_auc_micro_orig": roc_auc_o,
                "macro_precision_pert": macro_p_p,
                "macro_recall_pert": macro_r_p,
                "macro_f1_pert": macro_f1_p,
                "roc_auc_micro_pert": roc_auc_p,
                "delta_f1": delta_f1,
                "delta_auc": delta_auc,
            }
        ]
    )

    rob_path = OUT_DIR / f"robustness_{prefix}.csv"
    rob_df.to_csv(rob_path, index=False)

    print(
        f"[ROBUSTNESS] macro F1 orig={macro_f1_o:.3f}, pert={macro_f1_p:.3f}, "
        f"delta={delta_f1:.3f}; AUC orig={roc_auc_o:.3f}, pert={roc_auc_p:.3f}"
    )
    return rob_df


# -------------------------------------------------------------------
# DFR-like metrics
# -------------------------------------------------------------------

def compute_dfr_metrics(
    df: pd.DataFrame,
    X_test,
    y_test,
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    labels,
):
    """
    Approximations of the DFR metrics at the dataset / model level:

    - provenance completeness: fraction of rows with non-empty source
    - detection latency: inference time per message
    - replay success: re-running the model yields identical predictions
    """
    # Provenance completeness
    prov_complete = (df["source"].astype(str).str.len() > 0).mean()

    # Detection latency
    t0 = time.time()
    _ = clf.predict(vectorizer.transform(X_test))
    infer_time = time.time() - t0
    latency_ms = (infer_time / len(X_test)) * 1000.0

    # Replay success: re-run predictions and compare
    X_vec = vectorizer.transform(X_test)
    y_pred1 = clf.predict(X_vec)
    y_pred2 = clf.predict(X_vec)
    replay_success = (y_pred1 == y_pred2).mean()

    dfr_df = pd.DataFrame(
        [
            {
                "provenance_completeness": prov_complete,
                "mean_detection_latency_ms": latency_ms,
                "replay_success_rate": replay_success,
            }
        ]
    )
    dfr_path = OUT_DIR / "dfr_metrics_lr.csv"
    dfr_df.to_csv(dfr_path, index=False)

    print(
        f"[DFR] provenance={prov_complete:.3f}, latency={latency_ms:.2f}ms/msg, "
        f"replay_success={replay_success:.3f}"
    )
    return dfr_df


# -------------------------------------------------------------------
# Main: run ablation + robustness + DFR for LR
# -------------------------------------------------------------------

def main():
    X, y, src = load_dataset()
    labels = sorted(y.unique())
    X_train, X_test, y_train, y_test = train_test(X, y, test_size=0.2)

    # Attach sources only for DFR metrics later
    df_full = pd.DataFrame({"text": X, "label": y, "source": src})

    # --- MICRO (char TF-IDF) ---
    print("\n=== MICRO (lexical, char TF-IDF) ===")
    vec_micro = build_micro_vectorizer()
    X_train_micro = vec_micro.fit_transform(X_train)
    X_test_micro = vec_micro.transform(X_test)
    clf_micro, _, _, _ = train_lr_with_features(
        X_train_micro,
        y_train,
        X_test_micro,
        y_test,
        labels,
        model_name="LR",
        prefix="micro_lexical",
    )

    # --- MACRO (word n-grams) ---
    print("\n=== MACRO (contextual, word TF-IDF) ===")
    vec_macro = build_macro_vectorizer()
    X_train_macro = vec_macro.fit_transform(X_train)
    X_test_macro = vec_macro.transform(X_test)
    clf_macro, _, _, _ = train_lr_with_features(
        X_train_macro,
        y_train,
        X_test_macro,
        y_test,
        labels,
        model_name="LR",
        prefix="macro_contextual",
    )

    # --- COMBINED (full TF-IDF) ---
    print("\n=== COMBINED (full TF-IDF) ===")
    vec_full = build_combined_vectorizer()
    X_train_full = vec_full.fit_transform(X_train)
    X_test_full = vec_full.transform(X_test)
    clf_full, metrics_full, report_full, cm_full = train_lr_with_features(
        X_train_full,
        y_train,
        X_test_full,
        y_test,
        labels,
        model_name="LR",
        prefix="combined_full",
    )

    # OPTIONAL: Semantic-only ablation using SBERT
    # Uncomment if you install sentence-transformers and want a real "semantic" condition.
    # print("\n=== SEMANTIC (SBERT embeddings) ===")
    # X_train_sem, X_test_sem = build_semantic_embeddings(X_train, X_test)
    # clf_sem, _, _, _ = train_lr_with_features(
    #     X_train_sem,
    #     y_train,
    #     X_test_sem,
    #     y_test,
    #     labels,
    #     model_name="LR",
    #     prefix="semantic_only",
    # )

    # Robustness test on the full TF-IDF LR model
    evaluate_robustness(
        X_test,
        y_test,
        vec_full,
        clf_full,
        labels,
        prefix="combined_full",
    )

    # DFR-like metrics (provenance, latency, replay)
    compute_dfr_metrics(
        df_full,
        X_test,
        y_test,
        vec_full,
        clf_full,
        labels,
    )


if __name__ == "__main__":
    main()
    main()
