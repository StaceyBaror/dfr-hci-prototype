#!/usr/bin/env python3
"""
Generate ROC, PR, Confusion Matrix, and SHAP-style explanations as PNGs for the thesis.
Defaults match evaluate.py (samples/model paths). Headless-safe (Agg backend).

Outputs (in docs/figures by default):
  - confusion_matrix.png
  - roc.png
  - pr.png
  - shap-local.png        # A & B: local SHAP-style explanation for one phishing email
  - shap-global.png       # A: global token importance summary
  - model-panel.png       # C: combined panel (CM, ROC, PR, SHAP-local)
  - plots_manifest.json   # D: JSON manifest with top-k tokens and scores
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import joblib
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
    confusion_matrix,
)


# ----------------------------------------------------------------------
# Helpers for labels and loading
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


def load_predictions(samples_csv: Path, model_path: Path, threshold: float):
    """Load dataset, model, and compute probabilities + predictions."""
    df = pd.read_csv(samples_csv)

    text_col = next((c for c in ["text", "message", "content", "body"] if c in df.columns), None)
    label_col = next((c for c in ["label", "y", "target", "class"] if c in df.columns), None)
    if text_col is None or label_col is None:
        raise SystemExit(
            "CSV must have one text column (text/message/content/body) "
            "and one label column (label/y/target/class)."
        )

    texts = df[text_col].astype(str).tolist()
    y_true = df[label_col].apply(normalize_label).astype(int).values

    model = joblib.load(model_path)
    y_prob = model.predict_proba(texts)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    return y_true, y_pred, y_prob, texts, model


# ----------------------------------------------------------------------
# Core plots (ROC, PR, Confusion Matrix)
# ----------------------------------------------------------------------
def save_confusion(y_true, y_pred, out_dir: Path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure()
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks([0, 1], ["Benign", "Incident"])
    plt.yticks([0, 1], ["Benign", "Incident"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    path = out_dir / "confusion_matrix.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(path), cm.tolist()


def save_roc(y_true, y_prob, out_dir: Path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC (AUC={roc_auc:.3f})")
    plt.tight_layout()
    path = out_dir / "roc.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(path), float(roc_auc), fpr.tolist(), tpr.tolist()


def save_pr(y_true, y_prob, out_dir: Path):
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(rec, prec)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall (AUC={pr_auc:.3f})")
    plt.tight_layout()
    path = out_dir / "pr.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(path), float(pr_auc), rec.tolist(), prec.tolist()


# ----------------------------------------------------------------------
# SHAP-style explanations
#  - Local: one incident email (A + B)
#  - Global: aggregated token importance across incident samples (A + D)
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


def save_local_shap(texts, y_prob, model, out_dir: Path, index: int | None = None, top_k: int = 10):
    """
    Local SHAP-style explanation for one high-risk / incident email.
    Returns path + token list + importance scores + prob + short snippet.
    """
    if not len(texts):
        return None, [], [], None, ""

    if index is None:
        # Choose email with highest predicted probability
        index = int(np.argmax(y_prob))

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
    plt.title("Local token importance (SHAP-style leave-one-out)")
    plt.tight_layout()
    path = out_dir / "shap-local.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    snippet = text.strip().replace("\n", " ")
    if len(snippet) > 160:
        snippet = snippet[:157] + "..."

    return str(path), toks, scores, base_prob, snippet


def save_global_shap(texts, y_true, y_prob, model, out_dir: Path,
                     top_k: int = 15, max_docs: int = 30):
    """
    Global SHAP-style summary: aggregate token importance across multiple incident emails.
    Returns path + top tokens + scores.
    """
    n = len(texts)
    if n == 0:
        return None, [], []

    # Prefer incident samples; fall back to all if none
    incident_idx = [i for i, y in enumerate(y_true) if y == 1]
    if not incident_idx:
        incident_idx = list(range(n))

    # Limit documents to keep runtime manageable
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

    # Average Δp per token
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
    plt.title("Global token importance (SHAP-style summary)")
    plt.tight_layout()
    path = out_dir / "shap-global.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

    return str(path), toks, scores


# ----------------------------------------------------------------------
# Combined panel (C)
# ----------------------------------------------------------------------
def save_model_panel(out_dir: Path):
    """
    Build a 2x2 panel:
      [Confusion Matrix] [ROC]
      [PR]               [Local SHAP]
    Uses the already-saved PNGs if present.
    """
    cm_path = out_dir / "confusion_matrix.png"
    roc_path = out_dir / "roc.png"
    pr_path = out_dir / "pr.png"
    shap_local_path = out_dir / "shap-local.png"

    if not (cm_path.exists() and roc_path.exists() and pr_path.exists() and shap_local_path.exists()):
        # Not fatal; just skip combined panel
        return None

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    paths_titles = [
        (cm_path, "Confusion Matrix"),
        (roc_path, "ROC Curve"),
        (pr_path, "Precision–Recall"),
        (shap_local_path, "Local SHAP-style Explanation"),
    ]

    for ax, (p, title) in zip(axes.flatten(), paths_titles):
        img = mpimg.imread(p)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title)

    plt.tight_layout()
    out_path = out_dir / "model-panel.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    return str(out_path)


# ----------------------------------------------------------------------
# Main CLI
# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Generate thesis plots (ROC, PR, CM, SHAP-style local & global)."
    )
    p.add_argument("--samples", default="data/samples/samples.csv", help="Path to CSV dataset")
    p.add_argument("--model",   default="data/models/model.pkl",   help="Joblib model pipeline")
    p.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("THRESHOLD", 0.5)),
        help="Decision threshold (default 0.5 or $THRESHOLD)",
    )
    p.add_argument("--out", default="docs/figures", help="Output folder for images")
    p.add_argument(
        "--manifest",
        default="docs/evidence/plots_manifest.json",
        help="Where to write a JSON manifest",
    )
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, y_prob, texts, model = load_predictions(
        Path(args.samples), Path(args.model), float(args.threshold)
    )

    # Core plots
    cm_path, cm_json = save_confusion(y_true, y_pred, out_dir)
    roc_path, roc_auc, fpr, tpr = save_roc(y_true, y_prob, out_dir)
    pr_path, pr_auc, rec, prec = save_pr(y_true, y_prob, out_dir)

    # SHAP-style local & global
    shap_local_path, local_tokens, local_scores, local_prob, local_snippet = \
        save_local_shap(texts, y_prob, model, out_dir)

    shap_global_path, global_tokens, global_scores = \
        save_global_shap(texts, y_true, y_prob, model, out_dir)

    # Combined panel
    panel_path = save_model_panel(out_dir)

    # Manifest: D – top tokens and scores for use in thesis tables
    manifest = {
        "confusion_matrix_png": cm_path,
        "confusion_matrix": cm_json,
        "roc_png": roc_path,
        "roc_auc": roc_auc,
        "fpr": fpr,
        "tpr": tpr,
        "pr_png": pr_path,
        "pr_auc": pr_auc,
        "recall": rec,
        "precision": prec,
        "threshold": float(args.threshold),
        "n": int(len(y_true)),
    }

    if shap_local_path is not None:
        manifest.update(
            {
                "shap_local_png": shap_local_path,
                "shap_local_tokens": local_tokens,
                "shap_local_importance": local_scores,
                "shap_local_prob": local_prob,
                "shap_local_example": local_snippet,
            }
        )

    if shap_global_path is not None:
        manifest.update(
            {
                "shap_global_png": shap_global_path,
                "shap_global_tokens": global_tokens,
                "shap_global_importance": global_scores,
            }
        )

    if panel_path is not None:
        manifest["panel_png"] = panel_path

    Path(args.manifest).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
