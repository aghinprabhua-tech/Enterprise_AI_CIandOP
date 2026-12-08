from typing import Tuple

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_features_target(
    data: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features from the target column."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")

    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found. "
            f"Available columns: {list(data.columns)}"
        )

    if data.empty:
        raise ValueError("Input DataFrame is empty.")

    features = data.drop(columns=[target_column]).copy()
    target = data[target_column].copy()

    if features.empty:
        raise ValueError("No feature columns remain after removing target.")

    if target.isna().any():
        raise ValueError(
            f"Target column '{target_column}' contains missing values. "
            "Remove or resolve them before training."
        )

    return features, target


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
):
    """Split data before fitting preprocessing transformers."""

    if len(features) != len(target):
        raise ValueError("Features and target have different row counts.")

    stratify_values = target if stratify and target.nunique() > 1 else None

    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )


def build_preprocessor(
    features: pd.DataFrame,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a preprocessing transformer from feature data types."""

    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()

    categorical_columns = features.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    if not transformers:
        raise ValueError("No numeric or categorical feature columns were detected.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_preprocessing_pipeline(
    features: pd.DataFrame,
    estimator,
    scale_numeric: bool = True,
) -> Pipeline:
    """Combine preprocessing and estimator into one ML pipeline."""

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    features,
                    scale_numeric=scale_numeric,
                ),
            ),
            ("model", estimator),
        ]
    )


def prepare_features(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    scale_numeric: bool = True,
):
    """Fit preprocessing on training data only."""

    preprocessor = build_preprocessor(
        train_features,
        scale_numeric=scale_numeric,
    )

    train_processed = preprocessor.fit_transform(train_features)
    test_processed = preprocessor.transform(test_features)

    return preprocessor, train_processed, test_processed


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
