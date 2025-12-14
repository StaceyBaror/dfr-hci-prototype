# thesis_dataset/scripts/make_shap_local.py
#
# Local, SHAP/LIME-style explanations for TF-IDF logistic regression.
# Produces fig_shap_local.pdf with one example each for benign, fraud, phishing.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------
# Paths and config
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)

RANDOM_STATE = 42
TOP_K = 10  # number of features to display per example


def train_logreg_tfidf():
    """Train TF-IDF + multinomial logistic regression, same config as baseline."""
    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            "supervised_corpus.csv must contain 'text' and 'label' columns. "
            f"Columns found: {list(df.columns)}"
        )

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    le = LabelEncoder()
    y_int = le.fit_transform(labels)
    classes = list(le.classes_)

    X_train_texts, X_test_texts, y_train_int, y_test_int = train_test_split(
        texts,
        y_int,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_int,
    )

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
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train_int)

    return (
        clf,
        vectorizer,
        np.array(X_test_texts),
        np.array(y_test_int),
        classes,
    )


def pick_examples(classes, y_test_int, X_test_texts):
    """Pick one benign, one fraud, one phishing example from test set."""
    label_to_idx = {lab: i for i, lab in enumerate(classes)}

    desired_labels = ["benign", "fraud", "phishing"]
    selected_indices = []

    for lab in desired_labels:
        if lab not in label_to_idx:
            print(f"[WARN] Label '{lab}' not found in classes; skipping.")
            selected_indices.append(None)
            continue
        lab_idx = label_to_idx[lab]
        # find first occurrence in test labels
        idx_candidates = np.where(y_test_int == lab_idx)[0]
        if len(idx_candidates) == 0:
            print(f"[WARN] No test examples found for label '{lab}'.")
            selected_indices.append(None)
        else:
            selected_indices.append(idx_candidates[0])

    return desired_labels, selected_indices


def compute_contributions_for_sample(clf, vectorizer, X_test, sample_idx, pred_class_idx):
    """
    For a given sample and predicted class, compute feature contributions:
    contribution_j = x_j * w_{class,j}
    """
    # sparse row
    x_row = X_test[sample_idx]  # 1 x F sparse
    coefs = clf.coef_[pred_class_idx]  # (F,)

    # elementwise product in sparse form
    # convert to dense only for the non-zero features
    x_coo = x_row.tocoo()
    contrib = x_coo.data * coefs[x_coo.col]

    # map to feature names
    feature_names = np.array(vectorizer.get_feature_names_out())
    terms = feature_names[x_coo.col]

    return terms, contrib


def build_topk_bar_data(terms, contrib, top_k):
    """Return top_k features by absolute contribution."""
    # sort by absolute value, descending
    idx_sorted = np.argsort(np.abs(contrib))[::-1]
    idx_top = idx_sorted[:top_k]

    top_terms = terms[idx_top]
    top_contrib = contrib[idx_top]

    # sort so that smallest contribution at bottom in barh
    order = np.argsort(top_contrib)
    return top_terms[order], top_contrib[order]


def main():
    clf, vectorizer, X_test_texts, y_test_int, classes = train_logreg_tfidf()
    _, selected_indices = pick_examples(classes, y_test_int, X_test_texts)

    # Recompute X_test to align indices
    df = pd.read_csv(DATA_PATH)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    le = LabelEncoder()
    y_int = le.fit_transform(labels)

    X_train_texts, X_test_texts_full, y_train_int, y_test_int_full = train_test_split(
        texts,
        y_int,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_int,
    )
    X_test = vectorizer.transform(X_test_texts_full)

    # Predict classes for all test samples
    y_pred_int = clf.predict(X_test)

    label_to_idx = {lab: i for i, lab in enumerate(classes)}
    desired_labels = ["benign", "fraud", "phishing"]

    # -----------------------------------------------------
    # Prepare figure
    # -----------------------------------------------------
    plt.figure(figsize=(12, 4))
    subplot_idx = 1

    for desired_label, sample_idx in zip(desired_labels, selected_indices):
        if sample_idx is None:
            continue

        plt.subplot(1, 3, subplot_idx)

        # Predicted class for this sample
        pred_class_idx = y_pred_int[sample_idx]
        pred_label = classes[pred_class_idx]

        terms, contrib = compute_contributions_for_sample(
            clf, vectorizer, X_test, sample_idx, pred_class_idx
        )
        top_terms, top_contrib = build_topk_bar_data(terms, contrib, TOP_K)

        colors = ["tabblue" if c >= 0 else "tabred" for c in top_contrib]
        # fall back to default colors if tabblue/tabred not recognized
        # matplotlib will silently map them

        y_pos = np.arange(len(top_terms))
        plt.barh(y_pos, top_contrib, align="center")
        plt.yticks(y_pos, top_terms)
        plt.xlabel("Contribution to logit")
        plt.title(f"{desired_label} example (pred: {pred_label})")

        subplot_idx += 1

    plt.tight_layout()
    out_path = FIG_DIR / "fig_shap_local.pdf"
    plt.savefig(out_path)
    plt.close()

    print(f"[OK] Saved local explanation figure to {out_path}")


if __name__ == "__main__":
    main()
