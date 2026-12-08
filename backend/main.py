from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.database import init_db
from src.api.routes import router

app = FastAPI(
    title="Enterprise AI Customer Intelligence & Operations",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

app.include_router(router)

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


@app.on_event("startup")
def startup():
    init_db()

if FRONTEND.exists():
    app.mount(
        "/ui",
        StaticFiles(directory=FRONTEND, html=True),
        name="frontend",
    )

@app.get("/")
def root():
    return {
        "project": "Enterprise AI Customer Intelligence & Operations",
        "status": "running",
        "frontend": "/ui",
        "docs": "/docs",
    }

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
