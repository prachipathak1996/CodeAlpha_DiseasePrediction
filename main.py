"""
CodeAlpha Machine Learning Internship - Task 4
Disease Prediction from Medical Data

Dataset:
    Breast Cancer Wisconsin (Diagnostic), originally from the UCI Machine
    Learning Repository and bundled with scikit-learn as
    ``sklearn.datasets.load_breast_cancer``.

Important target-encoding note:
    scikit-learn encodes this dataset as malignant = 0 and benign = 1.
    For this project, malignant is the clinically important positive class,
    so the target is re-encoded before modelling as:
        malignant = 1 (positive class)
        benign    = 0 (negative class)
    All precision, recall, F1-score and ROC-AUC values reported here are
    therefore for detecting malignant cases.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Save plots to files; no display is required.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def positive_class_scores(model, X) -> np.ndarray:
    """
    Return scores for class 1 (malignant), used only for ROC-AUC.

    Models with a decision function (Logistic Regression and SVM) use that
    score, so the SVM does not need probability calibration. Random Forest
    uses its predicted probability for the malignant class.
    """
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    probabilities = model.predict_proba(X)
    positive_index = list(model.classes_).index(1)
    return probabilities[:, positive_index]


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict:
    """Train one model and evaluate it with malignant as positive class."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = positive_class_scores(model, X_test)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_malignant": float(
            precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_malignant": float(
            recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_malignant": float(
            f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "roc_auc_malignant": float(roc_auc_score(y_test, y_score)),
    }

    print(f"\n{name}")
    print("-" * len(name))
    for key, value in metrics.items():
        if key != "model":
            print(f"{key:22s}: {value:.4f}")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["benign (0)", "malignant (1)"],
            digits=4,
            zero_division=0,
        )
    )

    return {
        "name": name,
        "model": model,
        "metrics": metrics,
        "y_pred": y_pred,
        "y_score": y_score,
    }


def save_plot(fig, stem: str) -> list[Path]:
    """Save a figure as both PNG and SVG (SVG displays directly on GitHub)."""
    paths = [RESULTS_DIR / f"{stem}.png", RESULTS_DIR / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return paths


def save_confusion_matrix(y_test, y_pred, model_name: str) -> list[Path]:
    """Save a labelled confusion matrix for the best model."""
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Benign", "Malignant"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}\n(positive class: malignant)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()

    return save_plot(fig, "confusion_matrix")


def save_roc_curves(y_test, results: list[dict], best_name: str) -> list[Path]:
    """Save ROC curves for all compared models on one plot."""
    fig, ax = plt.subplots(figsize=(7, 6))

    for result in results:
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, result["y_score"], pos_label=1
        )
        line_width = 2.8 if result["name"] == best_name else 1.8
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=line_width,
            label=(
                f"{result['name']} "
                f"(AUC = {result['metrics']['roc_auc_malignant']:.4f})"
            ),
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (malignant recall)")
    ax.set_title("ROC Curves - Malignant as Positive Class")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    return save_plot(fig, "roc_curve")


def get_feature_scores(best_result: dict, X_test, y_test, feature_names) -> tuple[pd.Series, str, str]:
    """
    Return feature scores appropriate to the selected model.

    - Random Forest: built-in impurity-based feature importances.
    - Logistic Regression: absolute standardised coefficients.
    - RBF SVM: permutation importance on the test set, because an RBF SVM
      does not provide one coefficient per original feature.
    """
    model = best_result["model"]
    model_name = best_result["name"]

    if model_name == "Random Forest":
        scores = pd.Series(model.feature_importances_, index=feature_names)
        return scores, "Feature Importance", "Random Forest Feature Importances"

    if model_name == "Logistic Regression":
        coefficients = model.named_steps["classifier"].coef_[0]
        scores = pd.Series(np.abs(coefficients), index=feature_names)
        return (
            scores,
            "Absolute standardised coefficient",
            "Logistic Regression - Largest Absolute Coefficients",
        )

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="f1",
    )
    scores = pd.Series(permutation.importances_mean, index=feature_names)
    return scores, "Mean decrease in F1 when permuted", "SVM Permutation Importance"


def save_feature_plot(best_result: dict, X_test, y_test, feature_names) -> list[Path]:
    """Save a horizontal bar plot of the 15 highest-scoring features."""
    scores, x_label, title = get_feature_scores(
        best_result, X_test, y_test, feature_names
    )
    top_features = scores.sort_values(ascending=False).head(15).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_features.index, top_features.values, color="#2874A6")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Feature")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    return save_plot(fig, "feature_importance")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data and define malignant as the positive class
    # ------------------------------------------------------------------
    dataset = load_breast_cancer()
    feature_names = list(dataset.feature_names)
    X = pd.DataFrame(dataset.data, columns=feature_names)

    # sklearn: malignant=0, benign=1. This project: malignant=1, benign=0.
    y = (dataset.target == 0).astype(int)
    y = pd.Series(y, name="malignant")

    # ------------------------------------------------------------------
    # 2. Basic exploratory data analysis (EDA)
    # ------------------------------------------------------------------
    class_counts = y.value_counts().sort_index()
    missing_values = int(X.isna().sum().sum())
    duplicate_rows = int(X.duplicated().sum())

    print("Breast Cancer Wisconsin (Diagnostic) dataset")
    print("=" * 52)
    print(f"Rows: {X.shape[0]}")
    print(f"Features: {X.shape[1]}")
    print(f"Missing values: {missing_values}")
    print(f"Duplicate feature rows: {duplicate_rows}")
    print("\nClass distribution (project encoding):")
    print(f"  Benign    (0): {class_counts.loc[0]}")
    print(f"  Malignant (1): {class_counts.loc[1]}")
    print("\nFirst five feature columns - summary statistics:")
    print(X.iloc[:, :5].describe().round(3).to_string())

    eda_summary = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic)",
        "source": "UCI Machine Learning Repository, bundled with scikit-learn",
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "feature_names": feature_names,
        "missing_values": missing_values,
        "duplicate_feature_rows": duplicate_rows,
        "class_distribution_project_encoding": {
            "benign_0": int(class_counts.loc[0]),
            "malignant_1": int(class_counts.loc[1]),
        },
        "sklearn_original_encoding": {"malignant": 0, "benign": 1},
        "project_encoding": {"malignant_positive": 1, "benign_negative": 0},
    }
    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as file:
        json.dump(eda_summary, file, indent=2)

    # ------------------------------------------------------------------
    # 3. Stratified train/test split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Test rows:     {len(X_test)}")
    print(
        "Test-set malignant cases: "
        f"{int(y_test.sum())} of {len(y_test)}"
    )

    # ------------------------------------------------------------------
    # 4. Define and compare models
    # ------------------------------------------------------------------
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                    ),
                ),
            ]
        ),
        # Tree ensembles do not require feature scaling.
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = [
        evaluate_model(name, model, X_train, y_train, X_test, y_test)
        for name, model in models.items()
    ]

    # ------------------------------------------------------------------
    # 5. Select the best model
    # Criterion: highest F1-score for malignant cases;
    # tie-breaker: highest ROC-AUC for malignant cases.
    # ------------------------------------------------------------------
    best_result = max(
        results,
        key=lambda result: (
            result["metrics"]["f1_malignant"],
            result["metrics"]["roc_auc_malignant"],
        ),
    )
    best_name = best_result["name"]
    print(f"\nBest model by malignant F1-score (tie-break ROC-AUC): {best_name}")

    # ------------------------------------------------------------------
    # 6. Save metrics, comparison table, plots and trained model
    # ------------------------------------------------------------------
    comparison = pd.DataFrame([result["metrics"] for result in results])
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    metrics_output = {
        "dataset": "Breast Cancer Wisconsin (Diagnostic)",
        "positive_class": "malignant",
        "project_encoding": {"malignant": 1, "benign": 0},
        "sklearn_original_encoding": {"malignant": 0, "benign": 1},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selection_criterion": (
            "Highest F1-score for the malignant class; "
            "ROC-AUC used as the tie-breaker."
        ),
        "models": {
            result["name"]: {
                key: value
                for key, value in result["metrics"].items()
                if key != "model"
            }
            for result in results
        },
        "best_model": best_name,
        "best_model_metrics": {
            key: value
            for key, value in best_result["metrics"].items()
            if key != "model"
        },
        "best_model_confusion_matrix_labels": ["benign", "malignant"],
        "best_model_confusion_matrix": confusion_matrix(
            y_test, best_result["y_pred"], labels=[0, 1]
        ).tolist(),
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_output, file, indent=2)

    confusion_paths = save_confusion_matrix(y_test, best_result["y_pred"], best_name)
    roc_paths = save_roc_curves(y_test, results, best_name)
    feature_paths = save_feature_plot(best_result, X_test, y_test, feature_names)

    model_path = RESULTS_DIR / "best_model.joblib"
    joblib.dump(best_result["model"], model_path)

    print("\nSaved outputs:")
    for path in [
        RESULTS_DIR / "eda_summary.json",
        RESULTS_DIR / "metrics.json",
        RESULTS_DIR / "model_comparison.csv",
        *confusion_paths,
        *roc_paths,
        *feature_paths,
        model_path,
    ]:
        print(f"  - {path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
