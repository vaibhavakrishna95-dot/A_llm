"""FastAPI server and Web UI host for the Amity University Bengaluru College LLM."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import CollegeLLM
from .config import PROJECT_ROOT, Settings

WEB_DIR = PROJECT_ROOT / "web"


class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)


class CitationOut(BaseModel):
    chunk_id: str
    source_file: str
    section: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    provider: str
    college_name: str
    citations: list[CitationOut]


@lru_cache(maxsize=1)
def get_assistant() -> CollegeLLM:
    """Create and cache a singleton `CollegeLLM` instance."""
    return CollegeLLM(Settings.from_env())


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Amity University Bengaluru — College LLM API",
        version="1.0.0",
        description="Hybrid RAG + Pluggable LLM Assistant for Amity University Bengaluru.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, object]:
        assistant = get_assistant()
        return {
            "status": "ok",
            "college_name": assistant.settings.college_name,
            "provider": assistant.backend.provider_name,
            "indexed_chunks": len(assistant.chunks),
        }

    @application.get("/api/sources")
    def list_sources() -> dict[str, object]:
        assistant = get_assistant()
        files = sorted({c.source_file for c in assistant.chunks})
        return {
            "college_name": assistant.settings.college_name,
            "files": files,
            "total_chunks": len(assistant.chunks),
        }

    @application.post("/api/reindex")
    def reindex() -> dict[str, object]:
        assistant = get_assistant()
        count = assistant.reindex()
        return {"status": "reindexed", "total_chunks": count}

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        assistant = get_assistant()
        try:
            history = [{"role": t.role, "content": t.content} for t in payload.history]
            res = assistant.ask(payload.question, history=history)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc

        return ChatResponse(
            answer=res.answer,
            provider=res.provider,
            college_name=assistant.settings.college_name,
            citations=[
                CitationOut(
                    chunk_id=c.chunk_id,
                    source_file=c.source_file,
                    section=c.section,
                    score=c.score,
                )
                for c in res.citations
            ],
        )

    if WEB_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @application.get("/")
        def serve_ui() -> FileResponse:
            return FileResponse(Path(WEB_DIR) / "index.html")

    return application


app = create_app()
