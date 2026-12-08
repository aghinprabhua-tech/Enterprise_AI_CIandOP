from pathlib import Path
import unittest

from src.data_ingestion.data_loader import DataLoader
from src.data_ingestion.data_processing import DataProcessor
from src.data_ingestion.data_analyzer import DataAnalyzer


class TestDay1DataPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]

        cls.raw_dir = cls.root / "data" / "raw"
        cls.processed_dir = cls.root / "data" / "processed"
        cls.chart_dir = cls.root / "outputs" / "charts"
        cls.report_dir = cls.root / "reports"

        cls.loader = DataLoader()
        cls.raw_data = cls.loader.load_all()

        cls.processor = DataProcessor()
        cls.cleaned_data = cls.processor.process_all(cls.raw_data)

        cls.analyzer = DataAnalyzer()
        cls.analyzer.run_analysis()

    def test_raw_files_exist(self):
        files = ["customers.csv", "sales.csv", "employees.xlsx", "support_tickets.json"]

        for file in files:
            self.assertTrue((self.raw_dir / file).exists(), f"Missing raw file: {file}")

    def test_data_loader(self):
        expected = ["customers", "sales", "employees", "support_tickets"]

        for name in expected:
            self.assertIn(name, self.raw_data)
            self.assertIsNotNone(self.raw_data[name])
            self.assertFalse(self.raw_data[name].empty)

    def test_data_processor(self):
        self.assertIsNotNone(self.cleaned_data)

        for name in self.raw_data:
            self.assertIn(name, self.cleaned_data)

    def test_processed_files_exist(self):
        files = [
            "customers_cleaned.csv",
            "sales_cleaned.csv",
            "employees_cleaned.csv",
            "support_tickets_cleaned.csv",
        ]

        for file in files:
            self.assertTrue(
                (self.processed_dir / file).exists(), f"Missing processed file: {file}"
            )

    def test_cleaned_data_not_empty(self):
        for name, df in self.cleaned_data.items():
            self.assertGreater(len(df), 0, f"Cleaned dataset is empty: {name}")

    def test_charts_generated(self):
        charts = [
            "customer_distribution.png",
            "monthly_revenue.png",
            "sales_distribution.png",
            "customer_spending_scatter.png",
            "ticket_categories.png",
        ]

        for chart in charts:
            path = self.chart_dir / chart

            self.assertTrue(path.exists(), f"Chart not generated: {chart}")

            self.assertGreater(path.stat().st_size, 0, f"Chart is empty: {chart}")

    def test_pdf_report_generated(self):
        report = self.report_dir / "exploratory_report.pdf"

        self.assertTrue(report.exists(), "EDA PDF report not generated")

        self.assertGreater(report.stat().st_size, 0, "EDA PDF report is empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)
