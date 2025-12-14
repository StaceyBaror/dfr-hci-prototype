# thesis_dataset/scripts/summarize_deep_ablation.py
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE_DIR / "eval"

def load_model_report(name: str):
    path = EVAL_DIR / f"deep_classification_report_{name}.json"
    with open(path, "r") as f:
        return json.load(f)

def main():
    cnn = load_model_report("cnn")
    bi = load_model_report("bilstm_attention")
    ens = load_model_report("ensemble")

    rows = [
        ("CNN", cnn),
        ("BiLSTM-Attention", bi),
        ("Ensemble", ens),
    ]

    print("% LaTeX table: Deep models (overall metrics)")
    print("\\begin{table}[H]")
    print("\\centering")
    print("\\caption{Deep model performance across all classes.}")
    print("\\begin{tabular}{l c c c c c}")
    print("\\toprule")
    print("Model & Accuracy & Macro-F1 & ROC--AUC (micro) & Brier & ECE \\\\")
    print("\\midrule")
    for label, r in rows:
        acc = r["accuracy"]
        f1 = r["macro_f1"]
        auc = r.get("roc_auc_micro", float("nan"))
        brier = r.get("brier_mean", float("nan"))
        ece = r.get("ece", float("nan"))
        print(
            f"{label} & {acc:.3f} & {f1:.3f} & {auc:.3f} & {brier:.3f} & {ece:.3f} \\\\"
        )
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\label{tab:deep_models}")
    print("\\end{table}")

if __name__ == "__main__":
    main()
