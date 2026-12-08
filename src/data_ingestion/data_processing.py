from pathlib import Path

import pandas as pd
import requests


class DataProcessor:
    """Clean, validate, enrich and merge project datasets."""

    def __init__(self, processed_dir="data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def clean_dataframe(df):
        """Clean basic formatting and remove duplicate records."""

        cleaned = df.copy()

        cleaned.columns = (
            cleaned.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"[^\w]+", "_", regex=True)
            .str.strip("_")
        )

        cleaned = cleaned.drop_duplicates()

        for column in cleaned.select_dtypes(include=["object", "string"]).columns:

            cleaned[column] = cleaned[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )

        for column in cleaned.columns:

            if any(keyword in column for keyword in ["date", "time", "timestamp"]):

                cleaned[column] = pd.to_datetime(
                    cleaned[column], errors="coerce", format="mixed"
                )

        return cleaned.reset_index(drop=True)

    @staticmethod
    def missing_value_summary(df):
        """Return missing value counts and percentages."""

        summary = df.isnull().sum().to_frame(name="missing_count")

        summary["missing_percentage"] = (
            summary["missing_count"] / max(len(df), 1)
        ) * 100

        return summary

    def save_dataframe(self, name, df):
        """Save processed data as CSV."""

        output_path = self.processed_dir / f"{name}_cleaned.csv"

        df.to_csv(output_path, index=False)

        print(f"Saved dataset: {output_path}")

        return output_path

    def process_all(self, datasets):
        """Clean and save all loaded datasets."""

        cleaned_datasets = {}

        for name, df in datasets.items():

            print(f"\nCleaning dataset: {name}")

            cleaned_df = self.clean_dataframe(df)

            print("Original shape:", df.shape)
            print("Cleaned shape:", cleaned_df.shape)

            print(self.missing_value_summary(cleaned_df))

            self.save_dataframe(name, cleaned_df)

            cleaned_datasets[name] = cleaned_df

        return cleaned_datasets

    @staticmethod
    def merge_customers_sales(customers, sales, join_type="left"):
        """Merge customer and sales records using customer_id."""

        if "customer_id" not in customers.columns:
            raise KeyError("customer_id missing in customer dataset")

        if "customer_id" not in sales.columns:
            raise KeyError("customer_id missing in sales dataset")

        merged = pd.merge(
            customers,
            sales,
            on="customer_id",
            how=join_type,
            suffixes=("_customer", "_sale"),
        )

        return merged


class ExternalAPIEnricher:
    """Generic REST API client for external data enrichment."""

    def __init__(self, api_url, api_key=None, timeout=10):
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout

    def fetch_data(self, params=None):
        """Fetch external data with timeout and HTTP error handling."""

        headers = {}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.get(
                self.api_url, params=params, headers=headers, timeout=self.timeout
            )

            response.raise_for_status()

            return response.json()

        except requests.exceptions.Timeout:
            print("API request timed out.")
            return None

        except requests.exceptions.HTTPError as error:
            print(f"HTTP error: {error}")
            return None

        except requests.exceptions.RequestException as error:
            print(f"API connection error: {error}")
            return None

        except ValueError:
            print("API returned invalid JSON.")
            return None

    def enrich_record(self, record, lookup_key):
        """Fetch enrichment data for one record."""

        api_data = self.fetch_data(params={"query": lookup_key})

        if api_data is None:
            return record

        record.update({"external_api_data": api_data})

        return record


if __name__ == "__main__":

    sample_data = {
        "Customer ID": [101, 102, 102],
        "Customer Name": [" Alice ", "Bob", "Bob"],
        "Join Date": ["2024-01-01", "2024-02-01", "2024-02-01"],
    }

    df = pd.DataFrame(sample_data)

    processor = DataProcessor()

    cleaned_df = processor.clean_dataframe(df)

    print("\nCleaned Dataset:")
    print(cleaned_df)

    print("\nMissing Values:")
    print(processor.missing_value_summary(cleaned_df))

    processor.save_dataframe("test_data", cleaned_df)
