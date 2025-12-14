import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"

def main():
    df = pd.read_csv(DATA_PATH)
    X = df["text"].astype(str)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=200, n_jobs=-1)
        )
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)

    print("=== Classification report (precision/recall/F1) ===")
    print(classification_report(y_test, y_pred, digits=3))

    print("=== Confusion matrix ===")
    print(confusion_matrix(y_test, y_pred, labels=sorted(y.unique())))

    # Multi-class ROC AUC (OVR)
    classes = sorted(y.unique())
    y_test_bin = label_binarize(y_test, classes=classes)
    roc_auc = roc_auc_score(y_test_bin, y_prob, multi_class="ovr")
    print(f"Overall ROC-AUC (OVR, micro): {roc_auc:.3f}")

if __name__ == "__main__":
    main()
