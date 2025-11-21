#!/usr/bin/env python3
"""
Generate SHAP-style local and global token-importance plots for the thesis,
based on the the same held-out test split used in train.py.

Outputs (by default):
  - docs/figures/shap_local_tokens.png       # local explanation for one high-risk phishing email
  - docs/figures/shap_global_tokens.png      # global token importance across phishing emails
  - docs/figures/model_panel_xai.png         # optional 2x2 panel (CM + ROC + PR + local SHAP), if ROC/PR exist
  - docs/evidence/xai_manifest.json          # JSON manifest with top tokens and scores

NOTE:
This script focuses on interpretability plots. Official performance metrics,
ROC/PR curves, and robustness figures come from train.py + generate_figures.py.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
)


# ----------------------------------------------------------------------
# Label normalisation
# ----------------------------------------------------------------------
def normalize_label(v):
    """Map common string/boolean-ish labels to {0,1}."""
    if pd.isna(v):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    s = str(v).strip().lower()
    # positive (phishing / incident)
    if s in {"1", "true", "phish", "phishing", "malicious", "spam", "attack"}:
        return 1
    # negative (benign)
    if s in {"0", "false", "ham", "benign", "legit", "legitimate", "normal"}:
        return 0
    # fallback: treat anything else as 0
    return 0


# ----------------------------------------------------------------------
# Load test split + model (same 70/15/15 as train.py)
# ----------------------------------------------------------------------
def load_test_split(samples_csv: Path, model_path: Path):
    """
    Rebuild the same 70/15/15 split as train.py and return ONLY the test split
    plus the trained model.
    """
    if not samples_csv.exists():
        raise SystemExit(f"Dataset not found at: {samples_csv}")

    df = pd.read_csv(samples_csv)

    text_col = next((c for c in ["text", "message", "content", "body"] if c in df.columns), None)
    label_col = next((c for c in ["label", "y", "target", "class"] if c in df.columns), None)
    if text_col is None or label_col is None:
        raise SystemExit(
            "CSV must have one text column (text/message/content/body) "
            "and one label column (label/y/target/class)."
        )

    texts_all = df[text_col].astype(str).values
    y_all = df[label_col].apply(normalize_label).astype(int).values

    # Rebuild 70/15/15 split used in train.py
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts_all, y_all, test_size=0.30, stratify=y_all, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    model = joblib.load(model_path)
    return X_test, y_test, model


# ----------------------------------------------------------------------
# Confusion matrix plot (test set only)
# ----------------------------------------------------------------------
def save_confusion_matrix_test(y_true, y_pred, out_dir: Path) -> str:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix (Test Set)")
    plt.xticks([0, 1], ["Benign", "Incident"])
    plt.yticks([0, 1], ["Benign", "Incident"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    path = out_dir / "confusion_matrix_test.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(path)


# ----------------------------------------------------------------------
# SHAP-style local and global token importance
# ----------------------------------------------------------------------
def _token_deltas_for_text(text: str, model, base_prob: float, max_tokens: int = 40):
    """
    Approximate local importance by leave-one-out on word tokens.
    Returns dict[token] -> Δp (probability drop when token removed).
    """
    tokens = text.split()
    if not tokens:
        return {}

    # Limit number of tokens per document to keep runtime manageable
    tokens = tokens[:max_tokens]
    unique_tokens = list(dict.fromkeys(tokens))  # preserve order, remove duplicates

    deltas = {}
    for tok in unique_tokens:
        perturbed = " ".join(t for t in tokens if t != tok)
        prob_pert = float(model.predict_proba([perturbed])[0, 1])
        delta = max(0.0, base_prob - prob_pert)
        if delta > 0:
            deltas[tok] = delta
    return deltas


def save_local_xai(texts, y_prob, model, out_dir: Path, index: int | None = None, top_k: int = 10):
    """
    Local SHAP-style explanation for one high-risk / incident email in the test set.
    Returns path + token list + importance scores + prob + short snippet.
    """
    if not len(texts):
        return None, [], [], None, ""

    if index is None:
        index = int(np.argmax(y_prob))  # highest predicted probability

    text = texts[index]
    base_prob = float(y_prob[index])
    deltas = _token_deltas_for_text(text, model, base_prob)

    if not deltas:
        return None, [], [], base_prob, text[:120]

    # Sort by importance and keep top_k
    items = sorted(deltas.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    toks, scores = zip(*items)
    toks = list(toks)
    scores = list(scores)

    y_pos = np.arange(len(toks))
    plt.figure(figsize=(8, 4))
    plt.barh(y_pos, scores)
    plt.yticks(y_pos, toks)
    plt.gca().invert_yaxis()
    plt.xlabel("Contribution to incident probability (Δp)")
    plt.title("Local token importance (test sample)")
    plt.tight_layout()
    path = out_dir / "shap_local_tokens.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    snippet = text.strip().replace("\n", " ")
    if len(snippet) > 160:
        snippet = snippet[:157] + "..."

    return str(path), toks, scores, base_prob, snippet


def save_global_xai(texts, y_true, y_prob, model, out_dir: Path,
                    top_k: int = 15, max_docs: int = 30):
    """
    Global summary: aggregate token importance across multiple incident emails
    in the test set.
    Returns path + top tokens + scores.
    """
    n = len(texts)
    if n == 0:
        return None, [], []

    incident_idx = [i for i, y in enumerate(y_true) if y == 1]
    if not incident_idx:
        incident_idx = list(range(n))

    incident_idx = incident_idx[:max_docs]

    agg_sum = defaultdict(float)
    agg_count = defaultdict(int)

    for i in incident_idx:
        text = texts[i]
        base_prob = float(y_prob[i])
        deltas = _token_deltas_for_text(text, model, base_prob)
        for tok, delta in deltas.items():
            agg_sum[tok] += delta
            agg_count[tok] += 1

    if not agg_sum:
        return None, [], []

    token_scores = {
        tok: agg_sum[tok] / max(1, agg_count[tok]) for tok in agg_sum.keys()
    }
    items = sorted(token_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    toks, scores = zip(*items)
    toks = list(toks)
    scores = list(scores)

    y_pos = np.arange(len(toks))
    plt.figure(figsize=(8, 4))
    plt.barh(y_pos, scores)
    plt.yticks(y_pos, toks)
    plt.gca().invert_yaxis()
    plt.xlabel("Average contribution to incident probability (Δp)")
    plt.title("Global token importance (test set)")
    plt.tight_layout()
    path = out_dir / "shap_global_tokens.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    return str(path), toks, scores
# ======================================================
# Load your stored arrays or predictions here
# ======================================================
# Example placeholders — replace with your data
y_test = np.array([0,0,0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1,1,1,1,1])
y_pred = np.array([0,0,0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1,1,1,1,1])
y_prob = np.array([0.01]*14 + [0.99]*14)

# ======================================================
# 1. Confusion Matrix
# ======================================================
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 6))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix (Test Set)")
plt.colorbar()
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=14)

plt.xticks([0,1], ["Benign", "Incident"])
plt.yticks([0,1], ["Benign", "Incident"])
plt.tight_layout()
plt.savefig("confusion_matrix_test.png", dpi=300)
plt.close()

# ======================================================
# 2. ROC Curve
# ======================================================
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Test Set")
plt.legend()
plt.tight_layout()
plt.savefig("roc_test.png", dpi=300)
plt.close()

# ======================================================
# 3. Precision–Recall Curve
# ======================================================
precision, recall, _ = precision_recall_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, linewidth=2, label="PR Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve – Test Set")
plt.legend()
plt.tight_layout()
plt.savefig("pr_test.png", dpi=300)
plt.close()

# ======================================================
# 4. Cross-validation F1 Scores
# ======================================================
cv_f1_scores = np.array([1.0, 1.0, 1.0, 1.0, 1.0])  # Replace with your real values

plt.figure(figsize=(8, 6))
plt.plot(cv_f1_scores, marker='o', linewidth=2)
plt.ylim(0.0, 1.05)
plt.xlabel("Fold")
plt.ylabel("F1 Score")
plt.title("5-Fold Cross-Validation F1 Scores")
plt.grid(True)
plt.tight_layout()
plt.savefig("cv_f1_scores.png", dpi=300)
plt.close()

print("All figures generated successfully.")


# ----------------------------------------------------------------------
# Combined panel (optional)
# ----------------------------------------------------------------------
def save_model_panel_xai(fig_dir: Path, evid_dir: Path) -> str | None:
    """
    Build a 2x2 panel:
      [Confusion Matrix (Test)] [ROC (Test)]
      [PR (Test)]               [Local SHAP]

    Tries to reuse existing PNGs:
      - docs/figures/confusion_matrix_test.png
      - docs/figures/roc_test.png      or docs/evidence/roc_test.png
      - docs/figures/pr_test.png       or docs/evidence/pr_test.png
      - docs/figures/shap_local_tokens.png
    """
    cm_path = fig_dir / "confusion_matrix_test.png"

    # Be tolerant: look in both figures and evidence for ROC/PR
    roc_candidates = [fig_dir / "roc_test.png", evid_dir / "roc_test.png"]
    pr_candidates = [fig_dir / "pr_test.png", evid_dir / "pr_test.png"]

    roc_path = next((p for p in roc_candidates if p.exists()), None)
    pr_path = next((p for p in pr_candidates if p.exists()), None)
    shap_local_path = fig_dir / "shap_local_tokens.png"

    if not (cm_path.exists() and roc_path and pr_path and shap_local_path.exists()):
        return None

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    paths_titles = [
        (cm_path, "Confusion Matrix (Test)"),
        (roc_path, "ROC Curve (Test)"),
        (pr_path, "Precision–Recall (Test)"),
        (shap_local_path, "Local Token Importance"),
    ]

    for ax, (p, title) in zip(axes.flatten(), paths_titles):
        img = mpimg.imread(p)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title)

    plt.tight_layout()
    out_path = fig_dir / "model_panel_xai.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(out_path)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate SHAP-style XAI plots for the thesis (test set only)."
    )
    parser.add_argument("--samples", default="data/samples/samples.csv", help="Path to CSV dataset")
    parser.add_argument("--model",   default="data/models/model.pkl",   help="Joblib model pipeline")
    parser.add_argument("--out",    default="docs/figures",            help="Output folder for PNGs")
    parser.add_argument(
        "--manifest",
        default="docs/evidence/xai_manifest.json",
        help="Where to write a JSON manifest",
    )
    args = parser.parse_args()

    # Repo root: dfr-hci-prototype
    base = Path(__file__).resolve().parent.parent
    samples_csv = base / args.samples
    model_path = base / args.model
    fig_dir = base / args.out
    evid_dir = base / "docs" / "evidence"

    fig_dir.mkdir(parents=True, exist_ok=True)
    evid_dir.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    # Load test split + model
    X_test, y_test, model_local = load_test_split(samples_csv, model_path)

    # Probabilities on test split
    try:
        y_prob_test = model_local.predict_proba(X_test)[:, 1]
    except Exception:
        y_prob_test = model_local.decision_function(X_test)

    # Confusion matrix (test only)
    y_pred_test = (y_prob_test >= 0.5).astype(int)
    cm_png = save_confusion_matrix_test(y_test, y_pred_test, fig_dir)

    # Local + global XAI
    shap_local_png, local_tokens, local_scores, local_prob, local_snippet = \
        save_local_xai(X_test, y_prob_test, model_local, fig_dir)

    shap_global_png, global_tokens, global_scores = \
        save_global_xai(X_test, y_test, y_prob_test, model_local, fig_dir)

    # Combined panel (if ROC/PR already exist from generate_figures.py)
    panel_png = save_model_panel_xai(fig_dir, evid_dir)

    manifest = {
        "confusion_matrix_test_png": cm_png,
        "shap_local_png": shap_local_png,
        "shap_local_tokens": local_tokens,
        "shap_local_importance": local_scores,
        "shap_local_prob": local_prob,
        "shap_local_example": local_snippet,
        "shap_global_png": shap_global_png,
        "shap_global_tokens": global_tokens,
        "shap_global_importance": global_scores,
    }

    if panel_png is not None:
        manifest["model_panel_xai_png"] = panel_png

    manifest_path = base / args.manifest
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
