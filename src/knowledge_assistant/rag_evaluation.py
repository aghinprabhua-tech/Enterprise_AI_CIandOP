import json
import csv
from pathlib import Path
from datetime import datetime

from datasets import Dataset

from src.knowledge_assistant.rag import (
    retrieve,
    generate_answer,
    evaluate_with_ragas,
    FALLBACK_ANSWER,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GOLDEN_DATASET = PROJECT_ROOT / "data" / "evaluation" / "golden_dataset.json"

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

CSV_REPORT = REPORT_DIR / "rag_evaluation_report.csv"
JSON_REPORT = REPORT_DIR / "ragas_results.json"
MD_REPORT = REPORT_DIR / "rag_evaluation_report.md"


def load_golden_dataset(path=GOLDEN_DATASET):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("questions", data.get("data", []))

    if not isinstance(data, list):
        raise ValueError("Golden dataset must contain a list of questions.")

    valid_rows = []

    for item in data:
        if not isinstance(item, dict):
            continue

        question = item.get("question", item.get("query"))

        ground_truth = item.get(
            "ground_truth",
            item.get("reference_answer", item.get("expected_answer")),
        )

        if question and ground_truth:
            valid_rows.append(
                {
                    "question": str(question),
                    "ground_truth": str(ground_truth),
                }
            )

    if not valid_rows:
        raise ValueError(
            "No valid question and ground_truth pairs found " "in golden_dataset.json."
        )

    return valid_rows


def run_rag_evaluation(dataset_path=GOLDEN_DATASET):

    golden_data = load_golden_dataset(dataset_path)

    questions = []
    answers = []
    contexts = []
    ground_truths = []
    report_rows = []

    print(f"Evaluation questions: {len(golden_data)}")

    for index, item in enumerate(golden_data, start=1):

        question = item["question"]
        ground_truth = item["ground_truth"]

        print(f"[{index}/{len(golden_data)}] {question}")

        documents = retrieve(
            question,
            top_k=5,
            use_rewriting=False,
            use_hyde=False,
        )

        answer_result = generate_answer(
            question,
            documents,
        )

        answer = (
            answer_result.get("answer", FALLBACK_ANSWER)
            if isinstance(answer_result, dict)
            else str(answer_result)
        )

        retrieved_contexts = []

        for document in documents:
            if isinstance(document, dict):
                text = document.get(
                    "text",
                    document.get("content", ""),
                )
            else:
                text = str(document)

            if text:
                retrieved_contexts.append(text)

        questions.append(question)
        answers.append(answer)
        contexts.append(retrieved_contexts)
        ground_truths.append(ground_truth)

        report_rows.append(
            {
                "question": question,
                "answer": answer,
                "ground_truth": ground_truth,
                "contexts": retrieved_contexts,
                "retrieved_document_count": len(documents),
                "fallback_used": answer == FALLBACK_ANSWER,
            }
        )

    return {
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
        "rows": report_rows,
    }


def save_csv_report(rows, path=CSV_REPORT):

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "answer",
                "ground_truth",
                "contexts",
                "retrieved_document_count",
                "fallback_used",
            ],
        )

        writer.writeheader()

        for row in rows:
            csv_row = row.copy()
            csv_row["contexts"] = json.dumps(
                row["contexts"],
                ensure_ascii=False,
            )
            writer.writerow(csv_row)


def run_ragas_metrics(evaluation_data):

    result = evaluate_with_ragas(
        questions=evaluation_data["questions"],
        answers=evaluation_data["answers"],
        contexts=evaluation_data["contexts"],
        ground_truths=evaluation_data["ground_truths"],
    )

    if result is None:
        print("RAGAS evaluation failed.")
        return {}

    try:
        import pandas as pd

        scores_df = result.to_pandas()

        # Average numeric metric scores across evaluated questions
        numeric_scores = scores_df.select_dtypes(include="number")

        scores = numeric_scores.mean().to_dict()

        return {
            metric: float(score) for metric, score in scores.items() if pd.notna(score)
        }

    except Exception as error:
        print(f"Could not extract RAGAS scores: {error}")
        return {}


def save_json_report(rows, scores, path=JSON_REPORT):

    path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "evaluation_date": datetime.now().isoformat(),
        "total_questions": len(rows),
        "ragas_scores": scores,
        "question_results": rows,
    }

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )


def save_markdown_report(rows, scores, path=MD_REPORT):

    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# RAG Evaluation Report",
        "",
        f"Evaluation date: {datetime.now().isoformat()}",
        "",
        f"Total questions: {len(rows)}",
        "",
        "## RAGAS Scores",
        "",
    ]

    if scores:
        for metric, score in scores.items():
            lines.append(f"- **{metric}:** {score}")
    else:
        lines.append("RAGAS scores were unavailable.")

    fallback_count = sum(row["fallback_used"] for row in rows)

    lines.extend(
        [
            "",
            "## Retrieval Summary",
            "",
            f"- Questions evaluated: {len(rows)}",
            f"- Fallback answers: {fallback_count}",
            "",
            "## Results",
            "",
            "| Question | Retrieved Documents | Fallback |",
            "|---|---:|---|",
        ]
    )

    for row in rows:
        question = row["question"].replace("|", "\\|")
        lines.append(
            f"| {question} | "
            f"{row['retrieved_document_count']} | "
            f"{row['fallback_used']} |"
        )

    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "Review the RAGAS scores and retrieved contexts to assess "
            "answer grounding, relevance, and retrieval quality.",
            "",
        ]
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    print("=" * 55)
    print("DAY 4 - RAGAS EVALUATION")
    print("=" * 55)

    evaluation_data = run_rag_evaluation()

    rows = evaluation_data["rows"]

    save_csv_report(rows)

    print("\nRunning RAGAS metrics...")

    scores = run_ragas_metrics(evaluation_data)

    save_json_report(rows, scores)
    save_markdown_report(rows, scores)

    print("\nEvaluation completed.")
    print("CSV report:", CSV_REPORT)
    print("JSON report:", JSON_REPORT)
    print("Markdown report:", MD_REPORT)

    print("\nRAGAS scores:")

    for metric, score in scores.items():
        print(f"{metric}: {score}")


if __name__ == "__main__":
    main()
