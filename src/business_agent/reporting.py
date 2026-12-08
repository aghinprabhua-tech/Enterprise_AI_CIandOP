import json
import sqlite3
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.common.config import ROOT, DATABASE_PATH

OUTPUT = ROOT / "outputs"
REPORTS = OUTPUT / "reports"
CHARTS = OUTPUT / "charts"
EVALUATION = OUTPUT / "evaluation_results"


def generate_report():
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    EVALUATION.mkdir(parents=True, exist_ok=True)

    if not DATABASE_PATH.exists():
        print("Agent database not found. Start backend first.")
        return

    with sqlite3.connect(DATABASE_PATH) as db:
        df = pd.read_sql_query("SELECT * FROM audit_logs", db)

    csv_path = REPORTS / "agent_audit_report.csv"
    json_path = EVALUATION / "agent_audit_results.json"
    md_path = REPORTS / "agent_audit_report.md"
    chart_path = CHARTS / "agent_activity.png"

    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)

    counts = (
        df["event"].value_counts()
        if not df.empty and "event" in df
        else pd.Series(dtype=int)
    )

    with open(md_path, "w", encoding="utf-8") as file:
        file.write("# Day 5 Business Agent Audit Report\n\n")
        file.write(f"Total audit events: {len(df)}\n\n")
        file.write("## Event Summary\n\n")
        file.write(counts.to_markdown() if len(counts) else "No events yet.")
        file.write("\n\n## Output Files\n")
        file.write(f"- CSV: `{csv_path}`\n")
        file.write(f"- JSON: `{json_path}`\n")
        file.write(f"- Chart: `{chart_path}`\n")

    if len(counts):
        counts.plot(kind="bar", title="Business Agent Activity")
        plt.xlabel("Event")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(chart_path)
        plt.close()

    print("Generated:")
    print(csv_path)
    print(json_path)
    print(md_path)
    print(chart_path)


if __name__ == "__main__":
    generate_report()
