"""
Train and evaluate spam classifiers, then save the best one.

Run:    python train_model.py
Output: model/spam_model.joblib, results/metrics.json
"""
import json
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "emails.csv")
MODEL_PATH = os.path.join(BASE, "model", "spam_model.joblib")
METRICS_PATH = os.path.join(BASE, "results", "metrics.json")


def build_candidates():
    return {
        "Naive Bayes": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), stop_words="english", lowercase=True,
                            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"),
            MultinomialNB()),
        "Logistic Regression": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), stop_words="english", lowercase=True,
                            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b"),
            LogisticRegression(max_iter=1000)),
    }


def main():
    if not os.path.exists(DATA):
        raise SystemExit("Dataset not found. Run: python generate_data.py first.")

    df = pd.read_csv(DATA).dropna()
    X = df["text"].astype(str)
    y = (df["label"].str.lower() == "spam").astype(int)
    print(f"Loaded {len(df)} emails  |  spam={y.sum()}  ham={(1 - y).sum()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    results, best_name, best_f1 = {}, None, -1.0
    for name, pipe in build_candidates().items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        results[name] = metrics
        print(f"=== {name} ===")
        print(f"Accuracy: {metrics['accuracy']}  Precision: {metrics['precision']}  "
              f"Recall: {metrics['recall']}  F1: {metrics['f1']}")
        print(classification_report(y_test, pred, target_names=["ham", "spam"]))
        if metrics["f1"] > best_f1:
            best_name, best_f1 = name, metrics["f1"]

    print(f"Best model: {best_name} (F1 = {best_f1})")

    # Retrain the winning model on the full dataset before saving it.
    best = build_candidates()[best_name]
    best.fit(X, y)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best, MODEL_PATH)

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
