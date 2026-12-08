import json
import uuid

from src.common.config import MAX_AGENT_ITERATIONS, MAX_AGENT_COST_USD
from src.business_agent.tools import execute_tool, TOOL_FUNCTIONS
from src.business_agent.safety import check_input, check_output
from backend.database import (
    create_pending,
    audit,
    get_pending,
    resolve_pending,
)


def choose_tool(query):
    """Select a tool using simple keyword-based routing."""

    q = query.lower()

    if any(x in q for x in ["email", "send message"]):
        return "send_email", {
            "recipient": "",
            "subject": "Enterprise AI Agent Draft",
            "body": query,
        }

    if any(x in q for x in ["update crm", "update customer", "change customer"]):
        return "update_crm", {
            "record_id": "",
            "updates": {"note": query},
        }

    if any(x in q for x in ["sales", "revenue", "orders"]):
        return "query_sales_db", {"limit": 10}

    if any(x in q for x in ["predict", "churn", "ticket classification"]):
        task = "ticket" if "ticket" in q else "churn"
        return "ml_nlp_prediction", {
            "task": task,
            "text": query,
            "features": {},
        }

    if "http" in q or "api" in q:
        return "live_api_fetch", {"url": ""}

    return "hybrid_rag_search", {
        "query": query,
        "top_k": 5,
    }


def run_agent(query, session_id=None):
    """Run the business agent with safety and approval checks."""

    session_id = session_id or str(uuid.uuid4())

    safety = check_input(query)

    if not safety["safe"]:
        audit("agent_blocked_injection", {"session_id": session_id})

        return {
            "session_id": session_id,
            "answer": "Request blocked by safety checks.",
            "steps": [],
            "pending_action": None,
            "estimated_cost": 0.0,
        }

    steps = []
    pending_action = None
    total_cost = 0.0

    for iteration in range(MAX_AGENT_ITERATIONS):

        if total_cost >= MAX_AGENT_COST_USD:
            steps.append({"event": "cost_cap_reached"})
            audit("agent_cost_cap_reached", {"session_id": session_id})
            break

        tool, arguments = choose_tool(safety["masked_text"])

        steps.append(
            {
                "iteration": iteration + 1,
                "tool": tool,
                "event": "tool_selected",
            }
        )

        # Stop for human approval before executing write/send tools.
        if tool in {"send_email", "update_crm"}:
            action_id = create_pending(tool, arguments)

            pending_action = {
                "action_id": action_id,
                "tool": tool,
                "arguments": arguments,
                "status": "awaiting_approval",
            }

            audit(
                "agent_approval_requested",
                {
                    "session_id": session_id,
                    "action_id": action_id,
                    "tool": tool,
                },
            )

            steps.append({"event": "human_approval_required"})

            return {
                "session_id": session_id,
                "answer": "This action requires human approval.",
                "steps": steps,
                "pending_action": pending_action,
                "estimated_cost": total_cost,
            }

        try:
            result = execute_tool(tool, arguments)

            steps.append(
                {
                    "tool": tool,
                    "event": "tool_completed",
                    "result": result,
                }
            )

            answer = json.dumps(result, default=str)

            audit(
                "agent_completed",
                {
                    "session_id": session_id,
                    "tool": tool,
                },
            )

            return {
                "session_id": session_id,
                "answer": check_output(answer),
                "steps": steps,
                "pending_action": None,
                "estimated_cost": total_cost,
            }

        except Exception as exc:
            steps.append(
                {
                    "tool": tool,
                    "event": "tool_error",
                    "error": str(exc),
                }
            )

            audit(
                "agent_error",
                {
                    "session_id": session_id,
                    "tool": tool,
                    "error": str(exc),
                },
            )

            return {
                "session_id": session_id,
                "answer": "The selected tool failed to execute.",
                "steps": steps,
                "pending_action": None,
                "estimated_cost": total_cost,
            }

    return {
        "session_id": session_id,
        "answer": "Agent execution stopped at its configured limit.",
        "steps": steps,
        "pending_action": pending_action,
        "estimated_cost": total_cost,
    }


def approve_action(action_id, approved):
    """Approve or reject a pending mock email/CRM action."""

    action = get_pending(action_id)

    if not action or action["status"] != "pending":
        return {"error": "Pending action not found or already resolved"}

    tool = action["tool_name"]
    arguments = action["arguments"]

    if tool not in {"send_email", "update_crm"}:
        return {"error": "Action is not an approval-protected tool"}

    if not approved:
        resolved = resolve_pending(action_id, "rejected")

        if not resolved:
            return {"error": "Action could not be rejected"}

        audit("agent_action_rejected", {"action_id": action_id, "tool": tool})

        return {"status": "rejected", "action_id": action_id}

    try:
        result = TOOL_FUNCTIONS[tool](arguments)

        resolved = resolve_pending(action_id, "approved", result)

        if not resolved:
            return {"error": "Action was already resolved"}

        audit(
            "agent_action_approved",
            {
                "action_id": action_id,
                "tool": tool,
            },
        )

        return {
            "status": "approved",
            "action_id": action_id,
            "result": result,
        }

    except Exception as exc:
        audit(
            "agent_approval_error",
            {
                "action_id": action_id,
                "error": str(exc),
            },
        )

        return {"error": f"Approved action failed: {exc}"}


if __name__ == "__main__":
    print("=" * 50)
    print("DAY 5 - BUSINESS AGENT STANDALONE TEST")
    print("=" * 50)

    result = run_agent("Find the customer retention policy")

    print(json.dumps(result, indent=2, default=str))
