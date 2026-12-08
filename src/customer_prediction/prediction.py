from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.customer_prediction.preprocessing import (
    build_preprocessor,
    split_features_target,
    build_preprocessing_pipeline,
)

from src.customer_prediction.evaluation import (
    evaluate_classification,
    evaluate_regression,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


def _save_model(model, filename: str) -> Path:
    """Save a trained model into the approved models folder."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / filename
    joblib.dump(model, model_path)
    return model_path


def _validate_training_data(data: pd.DataFrame) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Training data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Training data is empty.")

    if data.shape[0] < 10:
        raise ValueError("At least 10 rows are recommended for model training.")


def train_churn_models(
    data: pd.DataFrame,
    target_column: str = "churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train and compare churn classification models."""

    _validate_training_data(data)

    features, target = split_features_target(
        data,
        target_column,
    )

    if target.nunique() < 2:
        raise ValueError("Churn target must contain at least two classes.")

    stratify = target if target.value_counts().min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    # XGBoost is an approved Day 2 model.
    try:
        from xgboost import XGBClassifier

        estimators["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            random_state=random_state,
            eval_metric="logloss",
        )
    except ImportError:
        print("XGBoost is not installed. " "Install it with: pip install xgboost")

    results = {}
    best_model = None
    best_f1 = -1.0

    for name, estimator in estimators.items():
        pipeline = build_preprocessing_pipeline(
            x_train,
            clone(estimator),
            scale_numeric=True,
        )

        pipeline.fit(x_train, y_train)

        metrics = evaluate_classification(
            pipeline,
            x_test,
            y_test,
        )

        results[name] = metrics

        print(f"\n{name}")
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value}")

        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_model = pipeline

    if best_model is None:
        raise RuntimeError("No churn model was successfully trained.")

    saved_path = _save_model(
        best_model,
        "churn_model.pkl",
    )

    return {
        "models": results,
        "best_model": best_model,
        "best_f1_score": best_f1,
        "saved_path": str(saved_path),
    }


def train_revenue_models(
    data: pd.DataFrame,
    target_column: str = "revenue",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train and compare Linear, Ridge, and Lasso regression."""

    _validate_training_data(data)

    features, target = split_features_target(
        data,
        target_column,
    )

    target = pd.to_numeric(target, errors="coerce")

    valid_rows = target.notna()
    features = features.loc[valid_rows]
    target = target.loc[valid_rows]

    if len(target) < 10:
        raise ValueError("Not enough valid numeric revenue target rows.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )

    estimators = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(
            alpha=0.01,
            max_iter=10000,
        ),
    }

    results = {}
    best_model = None
    best_r2 = float("-inf")

    for name, estimator in estimators.items():
        pipeline = build_preprocessing_pipeline(
            x_train,
            clone(estimator),
            scale_numeric=True,
        )

        pipeline.fit(x_train, y_train)

        metrics = evaluate_regression(
            pipeline,
            x_test,
            y_test,
        )

        results[name] = metrics

        print(f"\n{name}")
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value}")

        if metrics["r2_score"] > best_r2:
            best_r2 = metrics["r2_score"]
            best_model = pipeline

    if best_model is None:
        raise RuntimeError("No revenue model was successfully trained.")

    saved_path = _save_model(
        best_model,
        "revenue_model.pkl",
    )

    return {
        "models": results,
        "best_model": best_model,
        "best_r2_score": best_r2,
        "saved_path": str(saved_path),
    }


def train_customer_segmentation(
    data: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train K-Means segmentation and calculate elbow/silhouette values."""

    _validate_training_data(data)

    features = data.select_dtypes(include=["number"]).copy()

    if features.empty:
        raise ValueError(
            "K-Means requires numeric features. " "No numeric columns were found."
        )

    id_columns = [
        column
        for column in features.columns
        if column.lower()
        in {
            "customer_id",
            "id",
            "account_id",
        }
    ]

    features.drop(columns=id_columns, inplace=True, errors="ignore")

    if features.shape[1] == 0:
        raise ValueError("No numeric feature columns remain for segmentation.")

    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    scaled_features = preprocessing.fit_transform(features)

    if len(scaled_features) < 3:
        raise ValueError("At least 3 rows are required for segmentation.")

    max_k = min(10, len(scaled_features) - 1)
    elbow_scores = {}

    for k in range(1, max_k + 1):
        candidate = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=10,
        )
        candidate.fit(scaled_features)
        elbow_scores[k] = float(candidate.inertia_)

    if n_clusters < 2 or n_clusters > max_k:
        raise ValueError(f"n_clusters must be between 2 and {max_k}.")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )

    labels = model.fit_predict(scaled_features)

    if len(set(labels)) > 1:
        silhouette = float(silhouette_score(scaled_features, labels))
    else:
        silhouette = None

    _save_model(
        {
            "preprocessor": preprocessing,
            "model": model,
            "feature_columns": features.columns.tolist(),
        },
        "segmentation_model.pkl",
    )

    segmented_data = data.copy()
    segmented_data["customer_segment"] = labels

    return {
        "model": model,
        "preprocessor": preprocessing,
        "elbow_scores": elbow_scores,
        "silhouette_score": silhouette,
        "segmented_data": segmented_data,
        "saved_path": str(MODEL_DIR / "segmentation_model.pkl"),
    }


def load_model(filename: str):
    """Load a saved model from the approved models folder."""

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return joblib.load(model_path)


def predict_churn(data: pd.DataFrame):
    """Predict churn using the saved churn pipeline."""

    model = load_model("churn_model.pkl")
    return model.predict(data)


def predict_revenue(data: pd.DataFrame):
    """Predict revenue using the saved revenue pipeline."""

    model = load_model("revenue_model.pkl")
    return model.predict(data)


if __name__ == "__main__":
    import pandas as pd

    print("Starting preprocessing module test...")

    sample_data = pd.DataFrame(
        {
            "age": [25, 30, 40, 35, 50],
            "monthly_spend": [2000, 3000, 4500, 3500, 6000],
            "region": ["South", "North", "East", "South", "West"],
        }
    )

    print("\nSample data:")
    print(sample_data)

    preprocessor = build_preprocessor(sample_data)

    processed_data = preprocessor.fit_transform(sample_data)

    print("\nPreprocessing completed successfully!")
    print("Original data shape:", sample_data.shape)
    print("Processed data shape:", processed_data.shape)
    print("\nPreprocessing module test passed!")
