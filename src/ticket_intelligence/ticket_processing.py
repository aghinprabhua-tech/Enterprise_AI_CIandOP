import re
import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_TICKET_FILE = PROJECT_ROOT / "data" / "raw" / "support_tickets.json"


def clean_ticket_text(text: Any) -> str:
    """Normalize ticket text while preserving useful punctuation."""
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?$:/'-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_entities(text: str) -> dict:
    """Extract simple name, date, and monetary-amount patterns."""
    text = str(text)

    dates = re.findall(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
        r"\d{4}-\d{2}-\d{2}|"
        r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
        r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
        r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?\s+\d{1,2},?\s+\d{4})\b",
        text,
        flags=re.IGNORECASE,
    )

    money = re.findall(
        r"(?:₹|Rs\.?|INR|USD|\$|€|£)\s?\d[\d,]*(?:\.\d{1,2})?",
        text,
        flags=re.IGNORECASE,
    )

    names = re.findall(
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b",
        text,
    )

    return {
        "names": list(dict.fromkeys(names)),
        "dates": list(dict.fromkeys(dates)),
        "monetary_amounts": list(dict.fromkeys(money)),
    }


def process_ticket(ticket: dict) -> dict:
    """Clean one ticket and attach extracted entities."""
    if not isinstance(ticket, dict):
        raise TypeError("Ticket must be a dictionary.")

    text_key = next(
        (
            key
            for key in ("ticket_text", "description", "message", "text")
            if key in ticket
        ),
        None,
    )

    if text_key is None:
        raise ValueError(
            "Ticket text missing. Expected ticket_text, description, "
            "message, or text."
        )

    cleaned = clean_ticket_text(ticket[text_key])

    result = dict(ticket)
    result["cleaned_text"] = cleaned
    result["entities"] = extract_entities(str(ticket[text_key]))

    return result


def process_tickets(data: pd.DataFrame) -> pd.DataFrame:
    """Clean a DataFrame containing ticket text."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    text_column = next(
        (
            col
            for col in ("ticket_text", "description", "message", "text")
            if col in data.columns
        ),
        None,
    )

    if text_column is None:
        raise ValueError(
            "No ticket text column found. Available columns: " f"{list(data.columns)}"
        )

    result = data.copy()

    result["cleaned_text"] = result[text_column].apply(clean_ticket_text)

    result["entities"] = result[text_column].apply(extract_entities)

    return result


def load_ticket_data(file_path: str | Path = RAW_TICKET_FILE) -> pd.DataFrame:
    """Load support tickets from JSON."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Ticket file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return pd.DataFrame(data)

    if isinstance(data, dict):
        for key in ("tickets", "data", "records"):
            if key in data and isinstance(data[key], list):
                return pd.DataFrame(data[key])

        return pd.DataFrame([data])

    raise ValueError("JSON must contain a list of tickets or a ticket object.")


if __name__ == "__main__":
    print("=" * 60)
    print("DAY 3 - SUPPORT TICKET PROCESSING TEST")
    print("=" * 60)

    sample_ticket = {
        "ticket_id": "TEST-001",
        "ticket_text": (
            "Hello, my name is John Smith. "
            "I was charged Rs. 2500 on 2026-12-01. "
            "Please refund the amount."
        ),
    }

    try:
        result = process_ticket(sample_ticket)

        print("\nOriginal ticket:")
        print(sample_ticket["ticket_text"])

        print("\nCleaned ticket:")
        print(result["cleaned_text"])

        print("\nExtracted entities:")
        print(json.dumps(result["entities"], indent=4))

        print("\nStandalone test PASSED.")

    except Exception as error:
        print("\nStandalone test FAILED:", error)
        raise
