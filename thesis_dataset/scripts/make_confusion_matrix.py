# file: thesis_dataset/scripts/make_confusion_matrix.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EVAL_DIR = os.path.join("..", "eval")
OUT_DIR = os.path.join("..", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

cm_path = os.path.join(EVAL_DIR, "logreg_confusion_matrix.csv")
cm = pd.read_csv(cm_path, index_col=0).values  # adjust if format differs

class_names = ["benign", "fraud", "identity_theft", "impersonation", "phishing"]

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, aspect="equal")

ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)

# Show values in each cell
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j, i, int(cm[i, j]),
            ha="center", va="center",
        )

ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "fig_confusion_logreg.pdf")
plt.savefig(out_path)
plt.close()
print(f"Saved confusion matrix to {out_path}")
