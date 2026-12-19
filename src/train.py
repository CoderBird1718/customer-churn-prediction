"""Train and compare churn models, save the best one plus evaluation reports.

Usage: python src/train.py [--data data/telco_churn.csv]
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ["customerID"] if c in df.columns])
    # TotalCharges has blank strings for brand-new customers in the real dataset
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])


def main(data_path: Path) -> None:
    df = load_and_clean(data_path)
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    rows, fitted = [], {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y_test, proba),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        })
        fitted[name] = pipe
        print(f"{name}: ROC-AUC {rows[-1]['roc_auc']:.3f}  F1 {rows[-1]['f1']:.3f}")

    metrics = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).round(4)
    metrics.to_csv(ROOT / "reports" / "metrics.csv", index=False)
    print("\n", metrics.to_string(index=False))

    best_name = metrics.iloc[0]["model"]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # ROC curves for all models
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrix for best model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix - {best_name}")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Permutation importance on the raw input columns (easy to explain to a business reader)
    result = permutation_importance(best, X_test, y_test, scoring="roc_auc",
                                    n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.Series(result.importances_mean, index=X_test.columns).sort_values()
    imp.tail(10).plot.barh(figsize=(7, 4.5), color="#3b6ea5")
    plt.xlabel("Drop in ROC-AUC when feature is shuffled")
    plt.title("Top churn drivers")
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / "feature_importance.png", dpi=150)
    plt.close()
    imp.sort_values(ascending=False).round(4).to_csv(ROOT / "reports" / "feature_importance.csv")

    # Save model + metadata used by the Streamlit app
    joblib.dump(best, ROOT / "models" / "churn_model.joblib")
    meta = {
        "best_model": best_name,
        "columns": X.columns.tolist(),
        "numeric": X.select_dtypes(include=[np.number]).columns.tolist(),
        "categories": {c: sorted(X[c].astype(str).unique().tolist())
                       for c in X.select_dtypes(exclude=[np.number]).columns},
        "ranges": {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())]
                   for c in X.select_dtypes(include=[np.number]).columns},
    }
    (ROOT / "models" / "meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved model to models/churn_model.joblib and reports to reports/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "telco_churn.csv"))
    args = parser.parse_args()
    main(Path(args.data))
