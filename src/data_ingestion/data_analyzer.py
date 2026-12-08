from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


class DataAnalyzer:

    def __init__(self):
        self.root = Path(__file__).resolve().parents[2]
        self.data_dir = self.root / "data" / "processed"
        self.chart_dir = self.root / "outputs" / "charts"
        self.report_dir = self.root / "reports"

        self.chart_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.datasets = {}

        sns.set_theme(style="whitegrid")

    def load_data(self):
        self.datasets = {}

        files = {
            "customers": ["customers_cleaned.csv", "customers.csv"],
            "sales": ["sales_cleaned.csv", "sales.csv"],
            "employees": ["employees_cleaned.xlsx", "employees.xlsx"],
            "tickets": ["support_tickets_cleaned.json", "support_tickets.json"],
            "merged": ["merged_data.csv"],
        }

        raw_dir = self.root / "data" / "raw"

        for name, filenames in files.items():

            df = None

            for filename in filenames:

                processed_path = self.data_dir / filename

                raw_path = raw_dir / filename

                if processed_path.exists():
                    path = processed_path

                elif raw_path.exists():
                    path = raw_path

                else:
                    continue

                try:
                    if path.suffix.lower() == ".csv":
                        df = pd.read_csv(path)

                    elif path.suffix.lower() == ".xlsx":
                        df = pd.read_excel(path)

                    elif path.suffix.lower() == ".json":
                        try:
                            df = pd.read_json(path)
                        except ValueError:
                            import json

                            with open(path, "r", encoding="utf-8") as file:
                                records = json.load(file)

                            df = pd.json_normalize(records)

                    if df is not None and not df.empty:
                        self.datasets[name] = df

                        print(f"Loaded {name}: {path}")
                        print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

                        break

                except Exception as error:
                    print(f"Error loading {path}: {error}")

        if not self.datasets:
            print("No datasets found.")
            print(f"Processed folder: {self.data_dir}")
            print(f"Raw folder: {raw_dir}")

        return self.datasets

    # ---------------- HELPERS ----------------

    def get_data(self, preferred=None):
        preferred = preferred or []

        for name in preferred:
            if name in self.datasets:
                return self.datasets[name]

        for df in self.datasets.values():
            if not df.empty:
                return df

        return pd.DataFrame()

    def find_column(self, df, keywords):
        for column in df.columns:
            name = str(column).lower().replace(" ", "_")

            if any(word in name for word in keywords):
                return column

        return None

    def numeric_columns(self, df):
        return df.select_dtypes(include=np.number).columns.tolist()

    def save_chart(self, filename):
        path = self.chart_dir / filename

        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Chart saved: {path}")

    def analyze_customers(self):
        df = self.get_data(["customers", "merged"])

        plt.figure(figsize=(9, 5))

        if df.empty:
            plt.bar(["No Data"], [0])
            plt.title("Customer Distribution")

        else:
            column = self.find_column(
                df, ["segment", "category", "region", "city", "gender", "status"]
            )

            if column:
                counts = (
                    df[column].fillna("Unknown").astype(str).value_counts().head(10)
                )

                sns.barplot(x=counts.index, y=counts.values)
                plt.xlabel(column)
                plt.ylabel("Count")
                plt.title(f"Distribution by {column}")
                plt.xticks(rotation=30)

            else:
                counts = df.nunique().head(10)

                sns.barplot(x=counts.index, y=counts.values)
                plt.xlabel("Columns")
                plt.ylabel("Unique Values")
                plt.title("Dataset Column Diversity")
                plt.xticks(rotation=30)

        self.save_chart("customer_distribution.png")

    def analyze_revenue(self):
        df = self.get_data(["sales", "merged"])

        plt.figure(figsize=(9, 5))

        date_col = self.find_column(df, ["date", "time", "month", "year"])

        revenue_col = self.find_column(
            df, ["revenue", "sales_amount", "total_amount", "amount"]
        )

        if date_col and revenue_col:
            temp = df[[date_col, revenue_col]].copy()

            temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")

            temp[revenue_col] = pd.to_numeric(temp[revenue_col], errors="coerce")

            temp = temp.dropna()

            if not temp.empty:
                temp["Month"] = temp[date_col].dt.to_period("M").astype(str)

                monthly = temp.groupby("Month")[revenue_col].sum()

                monthly.plot(marker="o")

                plt.xlabel("Month")
                plt.ylabel("Revenue")
                plt.title("Monthly Revenue Trend")
                plt.xticks(rotation=45)

            else:
                self.fallback_line()

        else:
            self.fallback_line()

        self.save_chart("monthly_revenue.png")

    def fallback_line(self):
        if self.datasets:
            names = list(self.datasets.keys())
            rows = [len(df) for df in self.datasets.values()]

            plt.plot(names, rows, marker="o")

            plt.xlabel("Dataset")
            plt.ylabel("Number of Records")
            plt.title("Dataset Record Count Trend")

        else:
            plt.plot([0, 1], [0, 0], marker="o")
            plt.title("No Dataset Available")

    # ---------------- CHART 3: HISTOGRAM ----------------

    def analyze_sales(self):
        df = self.get_data(["sales", "customers", "merged"])

        plt.figure(figsize=(9, 5))

        nums = self.numeric_columns(df)

        if nums:
            column = self.find_column(
                df, ["revenue", "amount", "price", "sales", "quantity"]
            )

            if column not in nums:
                column = nums[0]

            values = df[column].dropna()

            if not values.empty:
                sns.histplot(values, bins=20, kde=True)

                plt.xlabel(column)
                plt.ylabel("Frequency")
                plt.title(f"Distribution of {column}")

            else:
                plt.hist([0])
                plt.title("No Numeric Values")

        else:
            plt.hist(df.index, bins=20)

            plt.xlabel("Record Index")
            plt.ylabel("Frequency")
            plt.title("Record Distribution")

        self.save_chart("sales_distribution.png")

    def analyze_relationships(self):
        df = self.get_data(["sales", "merged", "customers"])

        plt.figure(figsize=(9, 5))

        nums = self.numeric_columns(df)

        x_col = self.find_column(df, ["quantity", "units", "count"])

        y_col = self.find_column(df, ["revenue", "amount", "price", "sales"])

        if x_col not in nums:
            x_col = nums[0] if nums else None

        if y_col not in nums or y_col == x_col:
            y_col = nums[1] if len(nums) > 1 else None

        if x_col and y_col:
            temp = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()

            if not temp.empty:
                sns.scatterplot(data=temp, x=x_col, y=y_col)

                plt.xlabel(x_col)
                plt.ylabel(y_col)
                plt.title(f"Relationship: {x_col} vs {y_col}")

            else:
                self.fallback_scatter(df)

        else:
            self.fallback_scatter(df)

        self.save_chart("customer_spending_scatter.png")

    def fallback_scatter(self, df):
        nums = self.numeric_columns(df)

        if nums:
            values = pd.to_numeric(df[nums[0]], errors="coerce").dropna()

            plt.scatter(values.index, values.values)

            plt.xlabel("Record Index")
            plt.ylabel(nums[0])
            plt.title(f"{nums[0]} by Record")

        else:
            plt.scatter(df.index, df.index)

            plt.xlabel("Record")
            plt.ylabel("Record")
            plt.title("Record Relationship")

    def analyze_categories(self):
        df = self.get_data(["tickets", "customers", "merged"])

        plt.figure(figsize=(8, 6))

        if not df.empty:
            column = self.find_column(
                df, ["category", "type", "priority", "status", "department"]
            )

            if column:
                counts = df[column].fillna("Unknown").astype(str).value_counts().head(8)

                counts.plot.pie(autopct="%1.1f%%")

                plt.ylabel("")
                plt.title(f"Distribution of {column}")

            else:
                counts = df.notna().sum().sort_values(ascending=False).head(8)

                counts.plot.pie(autopct="%1.1f%%")

                plt.ylabel("")
                plt.title("Data Availability by Column")

        else:
            plt.pie([1], labels=["No Data"])
            plt.title("Dataset Categories")

        self.save_chart("ticket_categories.png")

    def create_summary(self):
        lines = [
            "EXPLORATORY DATA ANALYSIS REPORT",
            "Enterprise AI Customer Intelligence & Operations",
            "",
        ]

        if not self.datasets:
            lines.append("No datasets were loaded.")
            return lines

        for name, df in self.datasets.items():
            lines.append(f"DATASET: {name.upper()}")
            lines.append(f"Rows: {df.shape[0]}")
            lines.append(f"Columns: {df.shape[1]}")
            lines.append(f"Duplicate rows: {df.duplicated().sum()}")
            lines.append(f"Missing values: {df.isnull().sum().sum()}")
            lines.append("")

            lines.append("COLUMN DATA TYPES:")

            for column, dtype in df.dtypes.items():
                lines.append(f"{column}: {dtype}")

            lines.append("")
            lines.append("MISSING VALUES BY COLUMN:")

            missing = df.isnull().sum()

            for column, count in missing.items():
                lines.append(f"{column}: {count}")

            lines.append("")

            numeric = df.select_dtypes(include=np.number)

            if not numeric.empty:
                lines.append("NUMERIC STATISTICS:")
                lines.append(str(numeric.describe().round(2)))
                lines.append("")

        return lines

    def generate_pdf_report(self):
        path = self.report_dir / "exploratory_report.pdf"

        pdf = canvas.Canvas(str(path), pagesize=A4)

        width, height = A4
        y = height - 50

        for line in self.create_summary():
            text = str(line)

            if y < 50:
                pdf.showPage()
                y = height - 50

            pdf.setFont("Helvetica", 9)
            pdf.drawString(40, y, text[:110])

            y -= 15

        pdf.save()

        print(f"EDA PDF report saved: {path}")

    def run_analysis(self):
        print("\nStarting Exploratory Data Analysis...\n")

        self.load_data()

        if not self.datasets:
            print("ERROR: No processed datasets were loaded.")
            print(f"Check folder: {self.data_dir}")
            return

        self.analyze_customers()
        self.analyze_revenue()
        self.analyze_sales()
        self.analyze_relationships()
        self.analyze_categories()

        self.generate_pdf_report()

        print("\nEDA completed successfully!")
        print(f"Charts folder: {self.chart_dir}")
        print(f"Report path: {self.report_dir / 'exploratory_report.pdf'}")


if __name__ == "__main__":
    analyzer = DataAnalyzer()
    analyzer.run_analysis()
