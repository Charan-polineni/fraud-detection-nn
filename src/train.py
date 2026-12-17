"""Train and evaluate a synthetic fraud classifier without test-set tuning."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

FEATURES = ["amount", "hour", "distance_from_home_km", "transactions_last_24h", "is_online"]
SEED = 42


def split_data(df, seed=SEED):
    """Create disjoint stratified 60/20/20 splits before any oversampling."""
    train, remainder = train_test_split(df, test_size=0.4, stratify=df["is_fraud"],
                                        random_state=seed)
    validation, test = train_test_split(remainder, test_size=0.5,
                                        stratify=remainder["is_fraud"], random_state=seed)
    return train, validation, test


def oversample_training(train, seed=SEED):
    legit = train[train.is_fraud == 0]
    fraud = train[train.is_fraud == 1]
    count = max(len(fraud), len(legit) // 4)
    fraud_up = resample(fraud, replace=True, n_samples=count, random_state=seed)
    return pd.concat([legit, fraud_up]).sample(frac=1, random_state=seed)


def select_threshold(y, scores):
    """Select highest validation F1; prefer higher threshold on ties."""
    candidates = np.arange(0.05, 1.0, 0.05)
    return float(max(candidates, key=lambda t: (f1_score(y, scores >= t, zero_division=0), t)))


def evaluate(y, scores, threshold):
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "threshold": float(threshold),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def train_and_evaluate(df):
    train, validation, test = split_data(df)
    balanced = oversample_training(train)
    models = {
        "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=500, random_state=SEED)), train),
        "neural_network": (make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=200, random_state=SEED,
            early_stopping=False)), balanced),
    }
    validation_reports, thresholds = {}, {}
    for name, (model, training) in models.items():
        model.fit(training[FEATURES], training["is_fraud"])
        scores = model.predict_proba(validation[FEATURES])[:, 1]
        thresholds[name] = select_threshold(validation["is_fraud"], scores)
        validation_reports[name] = evaluate(validation["is_fraud"], scores, thresholds[name])
    # The held-out test is never used for model or threshold selection.
    selected = max(models, key=lambda name: (validation_reports[name]["f1"], name))
    test_reports = {}
    for name, (model, _) in models.items():
        scores = model.predict_proba(test[FEATURES])[:, 1]
        test_reports[name] = evaluate(test["is_fraud"], scores, thresholds[name])
    report = {"seed": SEED, "selected_on_validation": selected,
              "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
              "test_fraud_rate": float(test["is_fraud"].mean()),
              "validation": validation_reports, "test": test_reports}
    artifact = {"model": models[selected][0], "threshold": thresholds[selected],
                "model_name": selected, "features": FEATURES}
    return artifact, report, test


def main():
    df = pd.read_csv("data/transactions.csv")
    artifact, report, test = train_and_evaluate(df)
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    scores = artifact["model"].predict_proba(test[FEATURES])[:, 1]
    predictions = scores >= artifact["threshold"]
    print(classification_report(test["is_fraud"], predictions, digits=3))
    print(json.dumps(report, indent=2))
    ConfusionMatrixDisplay.from_predictions(test["is_fraud"], predictions)
    plt.title("Fraud detection - held-out test")
    plt.savefig("results/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    joblib.dump(artifact, "models/fraud_model.joblib")
    Path("results/metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
