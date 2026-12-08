import json
import uuid

from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.common.config import API_KEY
from src.business_agent.agent import run_agent, approve_action
from src.knowledge_assistant.rag import retrieve, ask
from backend.database import audit, get_history, save_history

router = APIRouter()


def protect(x_api_key):
    """Validate API key when configured."""

    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
        )


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=5000)


class ChatRequest(Query):
    session_id: str | None = None


class AgentRequest(Query):
    session_id: str | None = None


class ApprovalRequest(BaseModel):
    approved: bool


class PredictionRequest(BaseModel):
    features: dict = Field(default_factory=dict)
    text: str = ""


class DocumentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/predict/churn")
def predict_churn(
    body: PredictionRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    try:
        from src.customer_prediction.prediction import predict_churn

        return {"prediction": predict_churn(body.features)}

    except Exception as exc:
        raise HTTPException(
            status_code=501,
            detail=f"Churn prediction unavailable: {exc}",
        )


@router.post("/predict/ticket")
def predict_ticket(
    body: PredictionRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    try:
        from src.ticket_intelligence.classification import classify_ticket

        return {"prediction": classify_ticket(body.text)}

    except Exception as exc:
        raise HTTPException(
            status_code=501,
            detail=f"Ticket prediction unavailable: {exc}",
        )


@router.post("/analyze/document")
def analyze_document(
    body: DocumentRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    try:
        from src.document_analyzer.document_analysis import analyze_document

        return analyze_document(body.text)

    except Exception as exc:
        raise HTTPException(
            status_code=501,
            detail=f"Document analysis unavailable: {exc}",
        )


@router.post("/search")
def search(
    body: Query,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    try:
        docs = retrieve(
            body.query,
            top_k=5,
            use_rewriting=False,
        )

        return {
            "results": docs,
            "count": len(docs),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {exc}",
        )


@router.post("/chat")
def chat(
    body: ChatRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    session_id = body.session_id or str(uuid.uuid4())

    history = get_history(session_id, limit=20)

    try:
        answer = ask(body.query)

        save_history(session_id, "user", body.query)
        save_history(session_id, "assistant", answer)

        audit(
            "chat_completed",
            {
                "session_id": session_id,
                "history_messages": len(history),
            },
        )

    except Exception as exc:
        audit(
            "chat_error",
            {
                "session_id": session_id,
                "error": str(exc),
            },
        )

        raise HTTPException(
            status_code=500,
            detail=f"Chat failed: {exc}",
        )

    def stream():
        payload = {
            "session_id": session_id,
            "answer": answer,
        }

        yield f"data: {json.dumps(payload, default=str)}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
    )


@router.post("/agent/run")
def agent_run(
    body: AgentRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    try:
        return run_agent(body.query, body.session_id)

    except Exception as exc:
        audit("agent_route_error", {"error": str(exc)})

        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {exc}",
        )


@router.post("/agent/approve/{action_id}")
def agent_approve(
    action_id: int,
    body: ApprovalRequest,
    x_api_key: str = Header(default=""),
):
    protect(x_api_key)

    result = approve_action(action_id, body.approved)

    if "error" in result:
        raise HTTPException(
            status_code=400,
            detail=result["error"],
        )

    return result


if __name__ == "__main__":
    print("=" * 50)
    print("DAY 5 - API ROUTES STANDALONE TEST")
    print("=" * 50)

    print("Registered routes:")

    for route in router.routes:
        print(route.path, route.methods)

    print("API routes standalone test completed.")
