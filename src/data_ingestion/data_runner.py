from src.data_ingestion.data_loader import DataLoader
from src.data_ingestion.data_processing import DataProcessor


def main():

    print("=" * 50)
    print("ENTERPRISE AI CUSTOMER INTELLIGENCE")
    print("DAY 1: DATA INGESTION AND PROCESSING")
    print("=" * 50)

    loader = DataLoader("data/raw")

    processor = DataProcessor("data/processed")

    datasets = loader.load_all()

    print("\nRAW DATASET SUMMARY")

    for name, df in datasets.items():

        print(f"\nDataset: {name}")

        print("Rows:", df.shape[0])

        print("Columns:", df.shape[1])

        print("Column Names:", list(df.columns))

        print("\nMissing Values:")

        print(processor.missing_value_summary(df))

    cleaned_datasets = processor.process_all(datasets)

    print("\nCLEANED DATASETS")

    for name, df in cleaned_datasets.items():

        print(f"{name}: {df.shape}")

        print(f"Saved to data/processed/{name}_cleaned.csv")

    customers = cleaned_datasets["customers"]
    sales = cleaned_datasets["sales"]

    if "customer_id" in customers.columns and "customer_id" in sales.columns:

        merged_data = processor.merge_customers_sales(customers, sales)

        merged_data.to_csv("data/processed/merged_data.csv", index=False)

        print("\nMerged customer-sales dataset saved.")

    else:

        print("\nCustomer-sales merge skipped.")

        print("Check the dataset column names.")

    print("\nDAY 1 DATA INGESTION COMPLETED")


if __name__ == "__main__":
    main()
