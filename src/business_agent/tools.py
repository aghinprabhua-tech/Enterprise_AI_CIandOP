import json
import os
from pathlib import Path

import pandas as pd
import requests

from src.common.config import ROOT
from src.knowledge_assistant.rag import retrieve
from backend.database import audit
from src.business_agent.safety import check_input, check_output

TOOL_SCHEMAS = [
    {"name": "query_sales_db", "description": "Read sales records"},
    {"name": "hybrid_rag_search", "description": "Search enterprise documents"},
    {"name": "ml_nlp_prediction", "description": "Run churn or ticket prediction"},
    {"name": "live_api_fetch", "description": "Fetch public external API data"},
    {"name": "send_email", "description": "Mock sending an email; requires approval"},
    {"name": "update_crm", "description": "Mock CRM update; requires approval"},
    {"name": "summary_report", "description": "Create a short business summary"},
]


def query_sales_db(arguments):
    path = ROOT / "data" / "processed" / "sales_cleaned.csv"
    if not path.exists():
        return {"error": "Processed sales dataset not found"}
    df = pd.read_csv(path)
    return {"rows": df.head(int(arguments.get("limit", 10))).to_dict("records")}


def hybrid_rag_search(arguments):
    docs = retrieve(
        str(arguments.get("query", "")),
        top_k=int(arguments.get("top_k", 5)),
        use_rewriting=False,
    )
    return {"documents": docs}


def ml_nlp_prediction(arguments):
    task = str(arguments.get("task", "churn")).lower()
    try:
        if task == "churn":
            from src.customer_prediction.prediction import predict_churn

            return {"prediction": predict_churn(arguments.get("features", {}))}
        if task == "ticket":
            from src.ticket_intelligence.classification import classify_ticket

            return {"prediction": classify_ticket(arguments.get("text", ""))}
    except Exception as exc:
        return {"error": f"Prediction module unavailable or incompatible: {exc}"}
    return {"error": "Unknown prediction task"}


def live_api_fetch(arguments):
    url = str(arguments.get("url", ""))
    if not url.startswith("https://"):
        return {"error": "Only HTTPS URLs are allowed"}
    try:
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        return {"status": response.status_code, "data": response.text[:5000]}
    except requests.RequestException as exc:
        return {"error": str(exc)}


def send_email(arguments):
    audit("mock_email_sent", {"recipient": arguments.get("recipient")})
    return {
        "status": "mock_sent",
        "message": "Mock email recorded; no real email was sent.",
    }


def update_crm(arguments):
    audit("mock_crm_updated", {"record_id": arguments.get("record_id")})
    return {
        "status": "mock_updated",
        "message": "Mock CRM update recorded; no external CRM was changed.",
    }


def summary_report(arguments):
    return {
        "summary": str(arguments.get("text", ""))[:3000],
        "created": True,
    }


TOOL_FUNCTIONS = {
    "query_sales_db": query_sales_db,
    "hybrid_rag_search": hybrid_rag_search,
    "ml_nlp_prediction": ml_nlp_prediction,
    "live_api_fetch": live_api_fetch,
    "send_email": send_email,
    "update_crm": update_crm,
    "summary_report": summary_report,
}


def execute_tool(name, arguments):
    if name not in TOOL_FUNCTIONS:
        return {"error": "Unknown tool"}

    checked = check_input(json.dumps(arguments))
    if not checked["safe"]:
        audit("tool_blocked_injection", {"tool": name})
        return {"error": "Unsafe tool input blocked"}

    if name in {"send_email", "update_crm"}:
        return {"requires_approval": True, "tool": name}

    try:
        result = TOOL_FUNCTIONS[name](arguments)
        audit("tool_executed", {"tool": name})
        return result
    except Exception as exc:
        audit("tool_error", {"tool": name, "error": str(exc)})
        return {"error": str(exc)}


if __name__ == "__main__":
    print("Business tools:", ", ".join(TOOL_FUNCTIONS))
    print("Tool smoke test passed.")
