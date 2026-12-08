from pathlib import Path
import json
import joblib
import pandas as pd
import torch

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/support_tickets.json"
MODEL_PATH = ROOT / "models/ticket_model.pkl"
DISTILBERT_PATH = ROOT / "models/distilbert_model"

TEXT = "ticket_text"
TARGETS = ["category", "priority", "sentiment", "intent"]
BASE_MODEL = "distilbert-base-uncased"


# --------------------------------------------------
# TF-IDF CLASSIFIER
# --------------------------------------------------


def build_classifier():
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )


def validate_data(data):
    if isinstance(data, list):
        data = pd.DataFrame(data)

    required = [TEXT] + TARGETS

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Data must be a DataFrame or list.")

    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = data[required].dropna().copy()
    data[TEXT] = data[TEXT].astype(str).str.strip()

    for target in TARGETS:
        data[target] = data[target].astype(str).str.strip()

    data = data[data[TEXT] != ""].reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid training data.")

    return data


def train_ticket_classifier(data, model_path=MODEL_PATH):
    data = validate_data(data)
    models, metrics = {}, {}

    for target in TARGETS:
        x, y = data[TEXT], data[target]
        model = build_classifier()
        classes = y.nunique()
        test_size = max(int(len(y) * 0.2 + 0.5), classes)

        if (
            len(y) >= 10
            and y.value_counts().min() >= 2
            and len(y) - test_size >= classes
        ):
            try:
                x_train, x_test, y_train, y_test = train_test_split(
                    x, y, test_size=test_size, random_state=42, stratify=y
                )

                test_model = build_classifier()
                test_model.fit(x_train, y_train)
                pred = test_model.predict(x_test)

                metrics[target] = {
                    "accuracy": accuracy_score(y_test, pred),
                    "report": classification_report(y_test, pred, zero_division=0),
                }

            except ValueError:
                metrics[target] = {"note": "Evaluation skipped due to rare classes."}
        else:
            metrics[target] = {"note": "Evaluation skipped due to small dataset."}

        model.fit(x, y)
        models[target] = model
        print(f"{target} classifier trained.")

    bundle = {"models": models, "metrics": metrics}
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    print(f"TF-IDF models saved: {model_path}")
    return bundle


def load_ticket_classifier(model_path=MODEL_PATH):
    return joblib.load(model_path)


def classify_ticket(text, model_bundle=None):
    if not text or not isinstance(text, str):
        raise ValueError("Ticket text must be non-empty.")

    if model_bundle is None:
        model_bundle = load_ticket_classifier()

    return {
        target: model_bundle["models"][target].predict([text])[0] for target in TARGETS
    }


class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts, truncation=True, padding="max_length", max_length=128
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index]) for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index])
        return item


def train_distilbert(data, target="category"):
    data = data.dropna(subset=[TEXT, target]).copy()

    data[TEXT] = data[TEXT].astype(str)
    data[target] = data[target].astype(str)

    labels = sorted(data[target].unique())
    label_map = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    dataset = TicketDataset(
        data[TEXT].tolist(), data[target].map(label_map).tolist(), tokenizer
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(labels),
        id2label={i: label for label, i in label_map.items()},
        label2id=label_map,
    )

    args = TrainingArguments(
        output_dir=str(DISTILBERT_PATH / "training"),
        num_train_epochs=2,
        per_device_train_batch_size=4,
        save_strategy="epoch",
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(model=model, args=args, train_dataset=dataset)

    trainer.train()

    DISTILBERT_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DISTILBERT_PATH)
    tokenizer.save_pretrained(DISTILBERT_PATH)

    print(f"DistilBERT saved: {DISTILBERT_PATH}")
    return model, tokenizer, label_map


#


def predict_distilbert(text):
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_PATH)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        output = model(**inputs)

    label_id = output.logits.argmax(dim=1).item()
    return model.config.id2label[label_id]


def train_from_json():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("tickets", data)

    data = pd.DataFrame(data)

    train_ticket_classifier(data)
    train_distilbert(data, target="category")


if __name__ == "__main__":
    print("\nDAY 3 - TICKET CLASSIFICATION TEST\n")

    sample_data = pd.DataFrame(
        {
            TEXT: [
                "Payment failed on my account",
                "I cannot log into my account",
                "Application keeps crashing",
                "My invoice has an error",
                "Account access is blocked",
                "Website is not working",
            ],
            "category": [
                "billing",
                "account",
                "technical",
                "billing",
                "account",
                "technical",
            ],
            "priority": ["high", "high", "high", "medium", "high", "medium"],
            "sentiment": [
                "negative",
                "negative",
                "negative",
                "neutral",
                "negative",
                "negative",
            ],
            "intent": ["payment", "access", "problem", "payment", "access", "problem"],
        }
    )

    try:
        train_ticket_classifier(sample_data)

        print("\nTraining DistilBERT...")
        train_distilbert(sample_data, target="category")

        print("\nDistilBERT sample prediction:")
        print(predict_distilbert("I cannot access my account"))

        print("\nSTANDALONE TEST PASSED")

    except Exception as error:
        print("\nTEST FAILED:", error)
        raise
