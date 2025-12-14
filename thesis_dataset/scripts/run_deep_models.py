"""
run_deep_models.py

Train CNN, BiLSTM-Attention, and an ensemble on supervised_corpus.csv.

Requirements:
    pip install tensorflow

Run:
    (venv) cd thesis_dataset/scripts
    (venv) python run_deep_models.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Embedding,
    Conv1D,
    GlobalMaxPooling1D,
    Dense,
    Bidirectional,
    LSTM,
    Dropout,
    Input,
    Layer,
)
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data_processed" / "supervised_corpus.csv"
OUT_DIR = BASE_DIR / "data_processed"
OUT_DIR.mkdir(exist_ok=True, parents=True)


# -------------------------------------------------------------------
# Simple attention layer for BiLSTM-Attention
# -------------------------------------------------------------------

class SimpleAttention(Layer):
    def __init__(self, **kwargs):
        super(SimpleAttention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True,
        )
        super(SimpleAttention, self).build(input_shape)

    def call(self, x):
        # x: (batch, timesteps, features)
        e = tf.keras.backend.tanh(tf.keras.backend.dot(x, self.W) + self.b)
        a = tf.keras.backend.softmax(e, axis=1)
        output = x * a
        return tf.keras.backend.sum(output, axis=1)


# -------------------------------------------------------------------
# Dataset helpers
# -------------------------------------------------------------------

def load_dataset():
    df = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("supervised_corpus.csv must have columns: text, label")
    X = df["text"].astype(str)
    y = df["label"].astype(str)
    return X, y


def train_test(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


# -------------------------------------------------------------------
# Tokenization / sequences
# -------------------------------------------------------------------

def build_tokenizer(X_train, num_words=20000):
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)
    return tokenizer


def texts_to_padded(tokenizer, X, max_len=200):
    seqs = tokenizer.texts_to_sequences(X)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


# -------------------------------------------------------------------
# Models
# -------------------------------------------------------------------

def build_cnn_model(vocab_size, max_len, num_classes, embedding_dim=128, filters=128, kernel_size=5):
    model = Sequential(
        [
            Embedding(vocab_size, embedding_dim, input_length=max_len),
            Conv1D(filters, kernel_size, activation="relu"),
            GlobalMaxPooling1D(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def build_bilstm_attention_model(vocab_size, max_len, num_classes, embedding_dim=128, lstm_units=128):
    inputs = Input(shape=(max_len,))
    x = Embedding(vocab_size, embedding_dim, input_length=max_len)(inputs)
    x = Bidirectional(LSTM(lstm_units, return_sequences=True))(x)
    x = SimpleAttention()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------
# Training + metrics
# -------------------------------------------------------------------

def train_and_evaluate_keras_model(
    model: Model,
    X_train_seq,
    y_train_enc,
    X_test_seq,
    y_test_enc,
    label_names,
    model_name: str,
    epochs=5,
    batch_size=64,
):
    num_classes = len(label_names)

    y_train_cat = to_categorical(y_train_enc, num_classes=num_classes)
    y_test_cat = to_categorical(y_test_enc, num_classes=num_classes)

    model.fit(
        X_train_seq,
        y_train_cat,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    y_prob = model.predict(X_test_seq)
    y_pred_enc = np.argmax(y_prob, axis=1)

    # Metrics
    report = classification_report(
        y_test_enc,
        y_pred_enc,
        target_names=label_names,
        output_dict=True,
    )
    cm = confusion_matrix(y_test_enc, y_pred_enc)

    # ROC-AUC
    y_true_bin = label_binarize(y_test_enc, classes=list(range(num_classes)))
    roc_auc = roc_auc_score(y_true_bin, y_prob, average="micro")

    report_df = pd.DataFrame(report)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)

    report_path = OUT_DIR / f"classification_report_{model_name}.csv"
    cm_path = OUT_DIR / f"confusion_matrix_{model_name}.csv"

    report_df.to_csv(report_path)
    cm_df.to_csv(cm_path)

    macro = report["macro avg"]
    print(
        f"\n[{model_name}] acc={report['accuracy']:.3f}, "
        f"F1_macro={macro['f1-score']:.3f}, ROC-AUC_micro={roc_auc:.3f}"
    )

    return y_prob, report, cm, roc_auc


# -------------------------------------------------------------------
# Main: CNN, BiLSTM-Att, Ensemble
# -------------------------------------------------------------------

def main():
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test(X, y)
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_test_enc = label_encoder.transform(y_test)
    label_names = list(label_encoder.classes_)
    num_classes = len(label_names)

    tokenizer = build_tokenizer(X_train)
    vocab_size = min(len(tokenizer.word_index) + 1, 20000)
    max_len = 200

    X_train_seq = texts_to_padded(tokenizer, X_train, max_len=max_len)
    X_test_seq = texts_to_padded(tokenizer, X_test, max_len=max_len)

    # CNN
    print("\n=== CNN MODEL ===")
    cnn_model = build_cnn_model(vocab_size, max_len, num_classes)
    y_prob_cnn, _, _, _ = train_and_evaluate_keras_model(
        cnn_model,
        X_train_seq,
        y_train_enc,
        X_test_seq,
        y_test_enc,
        label_names,
        model_name="cnn",
        epochs=5,
        batch_size=64,
    )

    # BiLSTM-Attention
    print("\n=== BiLSTM-ATTENTION MODEL ===")
    bilstm_att_model = build_bilstm_attention_model(vocab_size, max_len, num_classes)
    y_prob_bilstm, _, _, _ = train_and_evaluate_keras_model(
        bilstm_att_model,
        X_train_seq,
        y_train_enc,
        X_test_seq,
        y_test_enc,
        label_names,
        model_name="bilstm_attention",
        epochs=5,
        batch_size=64,
    )

    # Ensemble (average probabilities of CNN + BiLSTM)
    print("\n=== ENSEMBLE (CNN + BiLSTM-ATT) ===")
    y_prob_ensemble = (y_prob_cnn + y_prob_bilstm) / 2.0
    y_pred_ens_enc = np.argmax(y_prob_ensemble, axis=1)

    report_ens = classification_report(
        y_test_enc,
        y_pred_ens_enc,
        target_names=label_names,
        output_dict=True,
    )
    cm_ens = confusion_matrix(y_test_enc, y_pred_ens_enc)
    y_true_bin = label_binarize(y_test_enc, classes=list(range(num_classes)))
    roc_auc_ens = roc_auc_score(y_true_bin, y_prob_ensemble, average="micro")

    report_ens_df = pd.DataFrame(report_ens)
    cm_ens_df = pd.DataFrame(cm_ens, index=label_names, columns=label_names)

    report_ens_path = OUT_DIR / "classification_report_ensemble.csv"
    cm_ens_path = OUT_DIR / "confusion_matrix_ensemble.csv"

    report_ens_df.to_csv(report_ens_path)
    cm_ens_df.to_csv(cm_ens_path)

    macro_ens = report_ens["macro avg"]
    print(
        f"\n[ENSEMBLE] acc={report_ens['accuracy']:.3f}, "
        f"F1_macro={macro_ens['f1-score']:.3f}, ROC-AUC_micro={roc_auc_ens:.3f}"
    )


if __name__ == "__main__":
    main()
