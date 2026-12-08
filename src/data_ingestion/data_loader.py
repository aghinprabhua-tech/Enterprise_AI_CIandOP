from pathlib import Path
import json
import pandas as pd


class DataLoader:
    """Load CSV, Excel and JSON datasets."""

    def __init__(self, raw_dir="data/raw"):
        self.raw_dir = Path(raw_dir)

    def get_file_path(self, filename):
        path = self.raw_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        return path

    def load_csv(self, filename):
        path = self.get_file_path(filename)
        return pd.read_csv(path)

    def load_excel(self, filename, sheet_name=0):
        path = self.get_file_path(filename)
        return pd.read_excel(path, sheet_name=sheet_name)

    def load_json(self, filename):
        path = self.get_file_path(filename)

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            records = data

        elif isinstance(data, dict):
            records = data.get("data", data.get("records", data))

            if isinstance(records, dict):
                records = [records]

        else:
            raise ValueError("Unsupported JSON dataset structure")

        return pd.json_normalize(records)

    def load_all(self):
        datasets = {
            "customers": self.load_csv("customers.csv"),
            "sales": self.load_csv("sales.csv"),
            "employees": self.load_excel("employees.xlsx"),
            "support_tickets": self.load_json("support_tickets.json"),
        }

        return datasets


if __name__ == "__main__":
    loader = DataLoader()
    data = loader.load_all()

    print("\nData loading completed successfully!")

    for name, df in data.items():
        print(f"\n{name}")
        print(f"Rows: {len(df)}")
        print(df.head())
