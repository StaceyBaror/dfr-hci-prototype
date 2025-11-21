import json
import time
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from collections import Counter

# -----------------------------
# Path setup
# -----------------------------
BASE = Path(__file__).resolve().parents[2]  # repo root
DATA = BASE / "data" / "samples" / "samples.csv"
MODELS = BASE / "data" / "models"
EVID = BASE / "docs" / "evidence"

MODELS.mkdir(parents=True, exist_ok=True)
EVID.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(DATA)
X = df["text"].astype(str).values
y = (df["label"] == "phishing").astype(int).values  # 1 = phishing, 0 = other

n_samples = len(X)
n_phishing = int(y.sum())
n_legit = n_samples - n_phishing

print(f"Loaded {n_samples} samples ({n_phishing} phishing, {n_legit} legitimate).")

# -----------------------------
# Train / validation / test split
# 70% train, 15% val, 15% test
# -----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42,
)

print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

# -----------------------------
# Base pipeline: TF–IDF + Logistic Regression
# -----------------------------
base_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(min_df=1, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=300, solver="liblinear"))
])

# -----------------------------
# 5-fold cross-validation on training data
# (estimate stability / variance)
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    base_pipe,
    X_train,
    y_train,
    cv=cv,
    scoring="f1",
)

cv_mean = float(np.mean(cv_scores))
cv_std = float(np.std(cv_scores))
print(f"5-fold CV F1 (train): mean={cv_mean:.4f}, std={cv_std:.4f}")

# -----------------------------
# Hyperparameter tuning (simple grid over C)
# -----------------------------
param_grid = {
    "clf__C": [0.1, 1.0, 10.0]
}

grid = GridSearchCV(
    base_pipe,
    param_grid=param_grid,
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

grid.fit(X_train, y_train)
best_model = grid.best_estimator_
best_C = grid.best_params_["clf__C"]
print(f"Best C from grid search: {best_C}")

# -----------------------------
# Optional: evaluate on validation set
# (for sanity check before final test)
# -----------------------------
y_val_pred = best_model.predict(X_val)
p_val, r_val, f1_val, _ = precision_recall_fscore_support(
    y_val, y_val_pred, average="binary", zero_division=0
)
print(f"Validation F1={f1_val:.4f}, Precision={p_val:.4f}, Recall={r_val:.4f}")

# -----------------------------
# Retrain on train+val with best hyperparameters
# before final test evaluation
# -----------------------------
X_train_full = np.concatenate([X_train, X_val])
y_train_full = np.concatenate([y_train, y_val])

best_model.fit(X_train_full, y_train_full)

# -----------------------------
# Final evaluation on held-out test set
# -----------------------------
y_test_pred = best_model.predict(X_test)
p_test, r_test, f1_test, _ = precision_recall_fscore_support(
    y_test, y_test_pred, average="binary", zero_division=0
)
cm_test = confusion_matrix(y_test, y_test_pred).tolist()

print(f"TEST F1={f1_test:.4f}, Precision={p_test:.4f}, Recall={r_test:.4f}")
print("Test confusion matrix:", cm_test)

# -----------------------------
# Robustness check:
# simple text perturbation + re-evaluation
# -----------------------------
def perturb_text(text: str, noise_level: float = 0.05) -> str:
    """
    Naïve perturbation:
    - randomly insert typos
    - sometimes add '!!!' or an emoji
    This simulates noisy / slightly modified phishing messages.
    """
    chars = list(text)
    for i in range(len(chars)):
        if random.random() < noise_level and chars[i].isalpha():
            # replace with a random lowercase letter (simple typo)
            chars[i] = chr(ord('a') + random.randint(0, 25))

    perturbed = "".join(chars)

    # Occasionally add extra symbols at the end
    if random.random() < 0.3:
        perturbed += " !!!"
    if random.random() < 0.3:
        perturbed += " 😊"

    return perturbed

random.seed(42)
X_test_perturbed = np.array([perturb_text(t) for t in X_test])

y_test_perturbed_pred = best_model.predict(X_test_perturbed)
p_rob, r_rob, f1_rob, _ = precision_recall_fscore_support(
    y_test, y_test_perturbed_pred, average="binary", zero_division=0
)
cm_rob = confusion_matrix(y_test, y_test_perturbed_pred).tolist()

print(f"ROBUSTNESS (perturbed test) F1={f1_rob:.4f}, Precision={p_rob:.4f}, Recall={r_rob:.4f}")
print("Robustness confusion matrix:", cm_rob)

# -----------------------------
# Save model (joblib)
# -----------------------------
model_path = MODELS / "model.pkl"
joblib.dump(best_model, model_path)
print("Model saved →", model_path)

# -----------------------------
# Forensic / reproducibility artefacts
# -----------------------------

# Version file
version_path = MODELS / "VERSION"
version_path.write_text("v0.2.0", encoding="utf-8")  # bumped from v0.1.0

# Dataset hash (full CSV bytes)
dataset_hash_path = MODELS / "DATASET.SHA256"
ds_bytes = DATA.read_bytes()
dataset_hash_path.write_text(hashlib.sha256(ds_bytes).hexdigest(), encoding="utf-8")

# -----------------------------
# Metrics / evidence JSONs
# -----------------------------
trained_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

metrics_eval = {
    "schema_version": "1.0",
    "trained_at": trained_at,
    "n_samples": int(n_samples),
    "class_distribution": {
        "phishing": int(n_phishing),
        "legitimate": int(n_legit),
    },
    "splits": {
        "train": int(len(X_train)),
        "val": int(len(X_val)),
        "test": int(len(X_test)),
    },
    "cv": {
        "k": 5,
        "f1_mean": cv_mean,
        "f1_std": cv_std,
    },
    "model": {
        "algo": "LogisticRegression",
        "C_best": float(best_C),
        "tfidf": {
            "ngram_range": [1, 2],
            "min_df": 1,
        },
    },
    "test_metrics": {
        "precision": float(p_test),
        "recall": float(r_test),
        "f1": float(f1_test),
        "confusion_matrix": cm_test,
    },
    "robustness_metrics": {
        "precision": float(p_rob),
        "recall": float(r_rob),
        "f1": float(f1_rob),
        "confusion_matrix": cm_rob,
        "note": "Perturbation: typos + symbols added to test messages",
    },
}

metrics_meta = {
    "trained_at": trained_at,
    "algo": "logreg",
    "notes": "TF-IDF + LogisticRegression with CV, grid search, robustness check",
    "version": "v0.2.0",
}

metrics_eval_path = EVID / "metrics_eval.json"
metrics_meta_path = EVID / "metrics_meta.json"

metrics_eval_path.write_text(json.dumps(metrics_eval, indent=2), encoding="utf-8")
metrics_meta_path.write_text(json.dumps(metrics_meta, indent=2), encoding="utf-8")

print("Metrics (eval) saved →", metrics_eval_path)
print("Metrics (meta) saved →", metrics_meta_path)
print("Dataset hash saved →", dataset_hash_path)
print("Version saved →", version_path)
