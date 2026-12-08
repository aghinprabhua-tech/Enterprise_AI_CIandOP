import numpy as np
import pandas as pd

from src.customer_prediction.preprocessing import (
    split_features_target,
    split_train_test,
    build_preprocessor,
    prepare_features,
)

from src.customer_prediction.prediction import (
    train_churn_models,
    train_revenue_models,
    train_customer_segmentation,
)

from src.ticket_intelligence.ticket_processing import (
    clean_ticket_text,
    process_ticket,
)

from src.ticket_intelligence.classification import (
    train_ticket_classifier,
)

from src.document_analyzer.document_reader import read_document


def sample_customer_data():
    np.random.seed(42)
    n = 120

    data = pd.DataFrame(
        {
            "age": np.random.randint(18, 70, n),
            "tenure": np.random.randint(1, 60, n),
            "monthly_charges": np.random.uniform(20, 150, n),
            "contract_type": np.random.choice(["monthly", "yearly"], n),
        }
    )

    data["churn"] = ((data["tenure"] < 15) | (data["monthly_charges"] > 110)).astype(
        int
    )

    data["revenue"] = data["tenure"] * data["monthly_charges"]

    return data


def test_split_features_target():
    data = sample_customer_data()

    X, y = split_features_target(data, "churn")

    assert "churn" not in X.columns
    assert len(X) == len(y)
    assert len(X) == 120


def test_build_preprocessor():
    data = sample_customer_data()
    X, _ = split_features_target(data, "churn")

    preprocessor = build_preprocessor(X)

    assert preprocessor is not None
    assert hasattr(preprocessor, "fit_transform")


def test_prepare_features():
    data = sample_customer_data()
    X, y = split_features_target(data, "churn")

    X_train, X_test, y_train, y_test = split_train_test(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor, train_processed, test_processed = prepare_features(X_train, X_test)

    assert preprocessor is not None
    assert train_processed.shape[0] == len(X_train)
    assert test_processed.shape[0] == len(X_test)
    assert len(y_train) + len(y_test) == len(y)


def test_train_churn_models():
    data = sample_customer_data()

    result = train_churn_models(
        data,
        target_column="churn",
    )

    assert "models" in result
    assert result["best_model"] is not None
    assert result["best_f1_score"] >= 0


def test_train_revenue_models():
    data = sample_customer_data()

    result = train_revenue_models(
        data,
        target_column="revenue",
    )

    assert "models" in result
    assert result["best_model"] is not None
    assert result["best_r2_score"] is not None


def test_train_customer_segmentation():
    data = sample_customer_data()

    result = train_customer_segmentation(
        data,
        n_clusters=4,
    )

    assert result["model"] is not None
    assert result["segmented_data"] is not None
    assert len(result["segmented_data"]) == len(data)


def test_clean_ticket_text():
    text = "  My INTERNET is NOT working!!!  "

    result = clean_ticket_text(text)

    assert isinstance(result, str)
    assert result.strip()
    assert "internet" in result.lower()


def test_process_ticket():
    ticket = {
        "ticket_text": "My internet connection is not working",
        "category": "technical",
        "priority": "high",
        "sentiment": "negative",
        "intent": "complaint",
    }

    result = process_ticket(ticket)

    assert isinstance(result, dict)
    assert result


def test_train_ticket_classifier(tmp_path):
    import pandas as pd

    data = pd.DataFrame(
        {
            "ticket_text": [
                "Internet is not working",
                "Network connection failed",
                "Cannot access my account",
                "Password reset problem",
                "Payment failed",
                "Billing issue",
                "Internet connection is slow",
                "Account login failed",
                "Incorrect payment charged",
                "Network error",
                "Forgot my password",
                "Wrong bill amount",
            ],
            "category": [
                "technical",
                "technical",
                "account",
                "account",
                "billing",
                "billing",
                "technical",
                "account",
                "billing",
                "technical",
                "account",
                "billing",
            ],
            "priority": [
                "high",
                "high",
                "medium",
                "low",
                "high",
                "medium",
                "low",
                "medium",
                "high",
                "low",
                "medium",
                "low",
            ],
            "sentiment": [
                "negative",
                "negative",
                "negative",
                "neutral",
                "negative",
                "neutral",
                "negative",
                "neutral",
                "negative",
                "neutral",
                "negative",
                "neutral",
            ],
            "intent": [
                "complaint",
                "complaint",
                "request",
                "request",
                "complaint",
                "inquiry",
                "complaint",
                "request",
                "inquiry",
                "complaint",
                "request",
                "inquiry",
            ],
        }
    )

    model_path = tmp_path / "ticket_model.pkl"

    result = train_ticket_classifier(
        data,
        model_path=str(model_path),
    )

    assert result is not None
    assert model_path.exists()


def test_read_document(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Enterprise AI customer intelligence document.",
        encoding="utf-8",
    )

    result = read_document(file_path)

    assert isinstance(result, str)
    assert "Enterprise AI" in result


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
