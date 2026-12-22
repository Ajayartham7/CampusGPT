"""
FastAPI backend for CampusGPT.

Key fixes over the original api.py:
  1. Uses a synchronous `def chat(...)` handler so LangChain/Groq/Chroma calls
     run in FastAPI's threadpool instead of blocking the async event loop.
  2. Returns deduplicated `sources` alongside `answer` (fully backward-compatible
     with frontends that only read `data.answer`).
  3. Adds `DELETE /chat/{session_id}` to clear a user's backend chat history.
  4. Reads allowed CORS origins from CORS_ORIGINS env var with localhost defaults.
  5. Removes unused imports and cleans up startup/error handling.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chatbot import clear_session_history, create_chain

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

chain = None


# ── Lifespan: initialize RAG chain at startup ────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global chain
    logger.info("Initializing CVR College Chatbot...")
    try:
        chain = create_chain()
        logger.info("Chatbot initialized successfully.")
    except Exception:
        logger.exception("Chatbot initialization failed.")
        raise

    yield

    logger.info("Shutting down chatbot...")


app = FastAPI(
    title="CVR College Chatbot API",
    lifespan=lifespan,
)


# ── CORS Configuration ───────────────────────────────────────────────────────

_default_origins = (
    "http://localhost:5173,"
    "http://localhost:5174,"
    "http://localhost:5175,"
    "http://localhost:3000"
)
allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request and Response Models ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., description="User question")
    session_id: str = Field(default="default", min_length=1, max_length=128)


class SourceItem(BaseModel):
    source: str
    section: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Synchronous handler so blocking LLM/embedding I/O runs in FastAPI's
    threadpool without stalling concurrent requests.
    """
    if chain is None:
        raise HTTPException(status_code=503, detail="Chatbot not ready yet")

    question = request.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        response = chain.invoke(
            {"question": question},
            config={"configurable": {"session_id": request.session_id}},
        )

        raw_sources = response.get("sources", [])
        sources = [
            SourceItem(
                source=str(item.get("source", "unknown")),
                section=str(item.get("section", "")),
            )
            for item in raw_sources
        ]

        return ChatResponse(
            answer=response["answer"],
            sources=sources,
        )

    except Exception:
        logger.exception("Chat processing failed for session '%s'", request.session_id)
        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Please try again.",
        )


@app.delete("/chat/{session_id}")
def reset_session(session_id: str) -> dict[str, str]:
    """Clear stored conversation history for a given session_id."""
    clear_session_history(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "chain_ready": chain is not None,
    }