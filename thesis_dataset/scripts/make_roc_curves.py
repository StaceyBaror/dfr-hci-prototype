# thesis_dataset/scripts/make_roc_curves.py

from pathlib import Path
import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "eval"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True, parents=True)


def main():
    npz_path = EVAL_DIR / "logreg_probs.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Could not find {npz_path}. "
                                "Run run_logreg_calibration_interpretability.py first.")

    # Load data saved by run_logreg_calibration_interpretability.py
    data = np.load(npz_path, allow_pickle=True)

    # These match the keys we now save in that script
    y_true = data["y_true"]        # shape (n_samples,)
    y_proba = data["y_proba"]      # shape (n_samples, n_classes)
    class_names = data["classes"]  # shape (n_classes,)

    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    class_names = [str(c) for c in class_names]

    n_classes = y_proba.shape[1]

    # One-vs-rest binarization for ROC per class
    y_true_oh = np.eye(n_classes)[y_true]

    # -----------------------------------------------------
    # Compute per-class ROC and micro-average ROC
    # -----------------------------------------------------
    fpr = {}
    tpr = {}
    roc_auc = {}

    # Per-class ROC
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_oh[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average ROC
    fpr["micro"], tpr["micro"], _ = roc_curve(
        y_true_oh.ravel(), y_proba.ravel()
    )
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # -----------------------------------------------------
    # Plot ROC curves
    # -----------------------------------------------------
    plt.figure(figsize=(7, 6))

    # Micro-average curve
    plt.plot(
        fpr["micro"],
        tpr["micro"],
        linestyle="-",
        linewidth=2.0,
        label=f"micro-average (AUC = {roc_auc['micro']:.3f})",
    )

    # Per-class curves
    for i, cls in enumerate(class_names):
        plt.plot(
            fpr[i],
            tpr[i],
            linestyle="--",
            linewidth=1.3,
            label=f"{cls} (AUC = {roc_auc[i]:.3f})",
        )

    # Chance line
    plt.plot([0, 1], [0, 1], linestyle=":", linewidth=1.0)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves – TF-IDF Logistic Regression")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    out_path = FIG_DIR / "fig_roc_logreg.pdf"
    plt.savefig(out_path)
    plt.close()

    print(f"Saved ROC curves figure to {out_path}")


if __name__ == "__main__":
    main()
