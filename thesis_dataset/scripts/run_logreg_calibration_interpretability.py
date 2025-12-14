# thesis_dataset/scripts/run_logreg_calibration_interpretability.py

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

# -------------------------------------------------------------------
# Paths and config
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"
OUT_DIR = BASE_DIR / "eval"
OUT_DIR.mkdir(exist_ok=True, parents=True)

RANDOM_STATE = 42


# -------------------------------------------------------------------
# Expected Calibration Error (ECE)
# -------------------------------------------------------------------

def compute_ece(y_true_int, proba, n_bins=10):
    """
    Expected Calibration Error (ECE) over max predicted probability (multi-class).

    Parameters
    ----------
    y_true_int : array-like, shape (n_samples,)
        True integer labels.
    proba : array-like, shape (n_samples, n_classes)
        Predicted probabilities.
    n_bins : int
        Number of confidence bins.
    """
    confidences = np.max(proba, axis=1)
    preds = np.argmax(proba, axis=1)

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
        bin_acc = (preds[mask] == y_true_int[mask]).mean()
        ece += np.abs(bin_acc - bin_conf) * (mask.sum() / n)

    return float(ece)


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    # ---------- Load data ----------
    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            "supervised_corpus.csv must contain 'text' and 'label' columns. "
            f"Columns found: {list(df.columns)}"
        )

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    # ---------- Label encoding ----------
    le = LabelEncoder()
    y_int = le.fit_transform(labels)
    classes = list(le.classes_)
    num_classes = len(classes)

    # 80/20 stratified split
    X_train_texts, X_test_texts, y_train_int, y_test_int = train_test_split(
        texts,
        y_int,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_int,
    )

    # ---------- TF-IDF representation ----------
    # Word-level n-grams (1–2) for lexical + shallow contextual cues
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=5,
        max_features=50000,
    )
    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)

    # ---------- Logistic Regression (multinomial) ----------
    clf = LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train_int)

    proba = clf.predict_proba(X_test)
    y_pred_int = np.argmax(proba, axis=1)

    # ---------- Save probabilities for ROC curves ----------
    # This is what make_roc_curves.py expects: logreg_probs.npz
    np.savez(
        OUT_DIR / "logreg_probs.npz",
        y_true=y_test_int,
        y_proba=proba,
        classes=np.array(classes),
    )

    # ---------- Classification metrics ----------
    report_dict = classification_report(
        y_test_int,
        y_pred_int,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test_int,
        y_pred_int,
        target_names=classes,
        zero_division=0,
    )

    acc = float((y_pred_int == y_test_int).mean())
    macro_f1 = float(report_dict["macro avg"]["f1-score"])

    # Multi-class ROC–AUC (OVR, micro-averaged)
    try:
        y_test_oh = np.eye(num_classes)[y_test_int]
        auc_micro = float(
            roc_auc_score(y_test_oh, proba, average="micro", multi_class="ovr")
        )
    except ValueError:
        auc_micro = float("nan")

    # ---------- Calibration: Brier + ECE ----------
    brier_per_class = {}
    brier_vals = []
    for i, cls in enumerate(classes):
        y_true_c = (y_test_int == i).astype(float)
        brier_c = brier_score_loss(y_true_c, proba[:, i])
        brier_per_class[cls] = float(brier_c)
        brier_vals.append(brier_c)
    brier_mean = float(np.mean(brier_vals))

    ece = compute_ece(y_test_int, proba, n_bins=10)

    # ---------- Interpretability: top features per class ----------
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_  # shape (C, F)

    top_k = 15
    top_features = {}
    for idx, cls in enumerate(classes):
        coef = coefs[idx]
        top_pos_idx = np.argsort(coef)[-top_k:][::-1]
        top_pos_terms = [
            {"term": feature_names[j], "weight": float(coef[j])}
            for j in top_pos_idx
        ]
        top_features[cls] = top_pos_terms

    # ---------- Confusion matrix ----------
    conf_mat = confusion_matrix(y_test_int, y_pred_int)
    conf_df = pd.DataFrame(conf_mat, index=classes, columns=classes)
    conf_df.to_csv(OUT_DIR / "logreg_confusion_matrix.csv")

    # ---------- Bundle results ----------
    results = {
        "model": "logreg_tfidf",
        "accuracy": acc,
        "macro_f1": macro_f1,
        "roc_auc_micro": auc_micro,
        "brier_mean": brier_mean,
        "brier_per_class": brier_per_class,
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
        "top_features": top_features,
    }

    # ---------- Save artifacts ----------
    with open(OUT_DIR / "logreg_calibration_interpretability.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(OUT_DIR / "logreg_classification_report.txt", "w") as f:
        f.write(report_text)

    print("\n=== LOGISTIC REGRESSION (TF-IDF) ===")
    print(f"accuracy={acc:.3f}, macro F1={macro_f1:.3f}, ROC-AUC_micro={auc_micro:.3f}")
    print(f"Brier_mean={brier_mean:.3f}, ECE={ece:.3f}")
    print("\nPer-class metrics:")
    for cls in classes:
        m = results["per_class"][cls]
        print(
            f"  {cls:15s} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"F1={m['f1']:.3f} (n={m['support']})"
        )

    print("\nTop indicative features per class:")
    for cls in classes:
        print(f"\n  Class: {cls}")
        for item in results["top_features"][cls]:
            print(f"    {item['term']:25s}  {item['weight']:+.4f}")

    print(
        f"\n[OK] Saved metrics and interpretability to "
        f"{OUT_DIR}/logreg_calibration_interpretability.json"
    )
    print(
        f"[OK] Saved confusion matrix to {OUT_DIR}/logreg_confusion_matrix.csv "
        f"and text report to {OUT_DIR}/logreg_classification_report.txt"
    )
    print(
        f"[OK] Saved probabilities for ROC curves to "
        f"{OUT_DIR}/logreg_probs.npz"
    )


if __name__ == "__main__":
    main()
