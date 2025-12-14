# file: thesis_dataset/scripts/make_cross_corpus_bars.py
import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = os.path.join("..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

experiments = ["CC1: no complaints→complaints", "CC2: no Enron→Enron"]
metrics = ["Accuracy", "Macro-F1", "ROC-AUC"]

# rows: experiment, cols: metric
logreg_vals = np.array([
    [0.000, 0.000, 0.127],  # CC1
    [0.023, 0.009, 0.365],  # CC2
])

cnn_vals = np.array([
    [0.053, 0.039, 0.271],  # CC1
    [0.000, 0.000, 0.144],  # CC2
])

x = np.arange(len(experiments))
width = 0.28

for m_idx, metric in enumerate(metrics):
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.bar(x - width/2, logreg_vals[:, m_idx], width, label="LogReg (TF--IDF)")
    ax.bar(x + width/2, cnn_vals[:, m_idx],    width, label="CNN")

    ax.set_xticks(x)
    ax.set_xticklabels(experiments, rotation=15, ha="right")
    ax.set_ylabel(metric)
    ax.set_ylim(0.0, 1.05)

    ax.legend(loc="upper right")
    plt.tight_layout()

    out_path = os.path.join(OUT_DIR, f"fig_cross_corpus_{metric.lower().replace('-', '')}.pdf")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved {metric} plot to {out_path}")
