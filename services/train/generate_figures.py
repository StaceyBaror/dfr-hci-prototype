import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score
)

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[2]  # repo root
MODELS = BASE / "data" / "models"
DATA = BASE / "data" / "samples"
EVID = BASE / "docs" / "evidence"

EVID.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Load model
# -------------------------------------------------------------------
model_path = MODELS / "model.pkl"
print(f"Loading model from: {model_path}")
model = joblib.load(model_path)

# -------------------------------------------------------------------
# Load metrics_eval.json for split sizes + CV + robustness
# -------------------------------------------------------------------
metrics_path = EVID / "metrics_eval.json"
print(f"Loading metrics from: {metrics_path}")

with metrics_path.open("r", encoding="utf-8") as f:
    metrics = json.load(f)

# -------------------------------------------------------------------
# Reconstruct test sets
# NOTE:
#   You must save X_test and y_test in train.py if you want exact reproducibility.
#   Here we simply reload the dataset and reconstruct the split.
# -------------------------------------------------------------------
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(DATA / "samples.csv")
X = df["text"].astype(str).values
y = (df["label"] == "phishing").astype(int).values

# Rebuild the 70/15/15 split used in train.py
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# -------------------------------------------------------------------
# ROC + AUC
# -------------------------------------------------------------------
try:
    y_test_scores = model.predict_proba(X_test)[:, 1]
except:
    # Some models don't have predict_proba, fallback to decision_function
    y_test_scores = model.decision_function(X_test)

fpr, tpr, _ = roc_curve(y_test, y_test_scores)
roc_auc = roc_auc_score(y_test, y_test_scores)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – Held-Out Test Set")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(EVID / "roc_test.png", dpi=300)
plt.close()
print("Saved: roc_test.png")

# -------------------------------------------------------------------
# Precision–Recall curve
# -------------------------------------------------------------------
prec, rec, _ = precision_recall_curve(y_test, y_test_scores)
ap = average_precision_score(y_test, y_test_scores)

plt.figure()
plt.step(rec, prec, where="post", label=f"AP = {ap:.2f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve – Held-Out Test Set")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(EVID / "pr_test.png", dpi=300)
plt.close()
print("Saved: pr_test.png")

# -------------------------------------------------------------------
# F1 clean vs perturbed (from metrics_eval.json)
# -------------------------------------------------------------------
f1_clean = metrics["test_metrics"]["f1"]
f1_perturbed = metrics["robustness_metrics"]["f1"]

plt.figure()
plt.bar(["Clean test", "Perturbed test"], [f1_clean, f1_perturbed])
plt.ylim(0, 1.0)
plt.ylabel("F1 score")
plt.title("F1 Comparison: Clean vs Perturbed Test Data")

# Label bars
plt.text(0, f1_clean + 0.02, f"{f1_clean:.2f}", ha="center")
plt.text(1, f1_perturbed + 0.02, f"{f1_perturbed:.2f}", ha="center")

plt.tight_layout()
plt.savefig(EVID / "f1_clean_vs_perturbed.png", dpi=300)
plt.close()
print("Saved: f1_clean_vs_perturbed.png")

# -------------------------------------------------------------------
# CV F1 distribution (from metrics_eval.json)
# -------------------------------------------------------------------
cv_mean = metrics["cv"]["f1_mean"]
cv_std = metrics["cv"]["f1_std"]

# For plot: generate synthetic values for illustration
# If you want exact fold scores, save them in train.py next time.
cv_values = [
    cv_mean - cv_std,
    cv_mean - cv_std / 2,
    cv_mean,
    cv_mean + cv_std / 2,
    cv_mean + cv_std
]

plt.figure()
plt.bar(range(1, 6), cv_values)
plt.ylim(0, 1.0)
plt.xlabel("Fold (synthetic reconstruction)")
plt.ylabel("F1 score")
plt.title("5-Fold Cross-Validation F1 Scores (Approximate)")
plt.tight_layout()
plt.savefig(EVID / "cv_f1_scores.png", dpi=300)
plt.close()
print("Saved: cv_f1_scores.png")

print("All figures generated successfully.")
