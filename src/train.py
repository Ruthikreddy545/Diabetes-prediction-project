# src/train.py
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, RocCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from utils import load_data, clean_data, split_X_y, FEATURES

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "diabetes.csv"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_and_save(y_true, y_pred, y_prob, tag: str):
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else float('nan')

    metrics = {
        "tag": tag,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist()
    }
    with open(REPORTS_DIR / f"metrics_{tag}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix
    plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"Confusion Matrix - {tag}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha='center', va='center')
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"confusion_matrix_{tag}.png", dpi=140)
    plt.close()

    # ROC Curve
    if y_prob is not None:
        plt.figure()
        RocCurveDisplay.from_predictions(y_true, y_prob)
        plt.title(f"ROC Curve - {tag}")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / f"roc_{tag}.png", dpi=140)
        plt.close()

    return metrics

def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Data file not found: {DATA_PATH}.")

    df = load_data(str(DATA_PATH))
    df = clean_data(df)
    X, y = split_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    candidates = {}

    logreg = LogisticRegression(max_iter=300)
    logreg.fit(X_train_sc, y_train)
    y_pred = logreg.predict(X_test_sc)
    y_prob = logreg.predict_proba(X_test_sc)[:, 1]
    m_logreg = evaluate_and_save(y_test, y_pred, y_prob, tag="logreg")
    candidates["logreg"] = (m_logreg["roc_auc"], logreg)

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_train_sc, y_train)
    y_pred = rf.predict(X_test_sc)
    y_prob = rf.predict_proba(X_test_sc)[:, 1]
    m_rf = evaluate_and_save(y_test, y_pred, y_prob, tag="rf")
    candidates["rf"] = (m_rf["roc_auc"], rf)

    best_name, (best_auc, best_model) = max(candidates.items(), key=lambda kv: kv[1][0])

    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")

    summary = {
        "best_model": best_name,
        "best_roc_auc": best_auc,
        "models_tried": {k: v[0] for k, v in candidates.items()},
        "features": FEATURES,
    }
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Training complete.")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
