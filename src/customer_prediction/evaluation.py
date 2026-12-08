from typing import Dict, Any

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_classification(
    model,
    x_test,
    y_test,
) -> Dict[str, Any]:
    """Evaluate a classification model."""

    predictions = model.predict(x_test)

    results = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ).tolist(),
    }

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(x_test)

            if probabilities.shape[1] == 2:
                results["roc_auc"] = float(
                    roc_auc_score(
                        y_test,
                        probabilities[:, 1],
                    )
                )
            else:
                results["roc_auc"] = float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
        except (ValueError, TypeError):
            results["roc_auc"] = None
    else:
        results["roc_auc"] = None

    return results


def evaluate_regression(
    model,
    x_test,
    y_test,
) -> Dict[str, float]:
    """Evaluate a regression model."""

    predictions = model.predict(x_test)

    mse = mean_squared_error(y_test, predictions)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2_score": float(r2_score(y_test, predictions)),
    }


if __name__ == "__main__":
    from sklearn.datasets import make_classification, make_regression
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    print("Starting evaluation module test...")

    X, y = make_classification(n_samples=200, n_features=5, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    classifier = make_pipeline(StandardScaler(), LogisticRegression())

    classifier.fit(X_train, y_train)

    print("\nClassification evaluation:")
    print(evaluate_classification(classifier, X_test, y_test))

    X, y = make_regression(n_samples=200, n_features=5, random_state=42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    regressor = make_pipeline(StandardScaler(), LinearRegression())

    regressor.fit(X_train, y_train)

    print("\nRegression evaluation:")
    print(evaluate_regression(regressor, X_test, y_test))

    print("\nEvaluation module test passed!")
