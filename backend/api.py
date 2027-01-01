"""FastAPI application for CVR College Student Query Assistant."""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException

logger = logging.getLogger("campusgpt.api")
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import EMBEDDING_MODEL_NAME, GROQ_API_KEY, GROQ_MODEL, MANIFEST_PATH, SQLITE_DB_PATH
from backend.ingestion.vector_store import VectorStoreManager
from backend.rag.chain import CampusRAGChain
from backend.structured.store import StructuredStore

app = FastAPI(
    title="CVR College Student Query Assistant API",
    version="2.0.0",
    description="Routed Hybrid RAG (SQLite + ChromaDB + BM25 + Groq) for CVR College of Engineering",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_rag_chain: Optional[CampusRAGChain] = None


def get_chain() -> CampusRAGChain:
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = CampusRAGChain()
    return _rag_chain


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default")
    debug: bool = Field(default=False)


class SourceItem(BaseModel):
    source: str
    section: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem] = []
    debug: Optional[Dict[str, Any]] = None


class ReindexRequest(BaseModel):
    force: bool = False


@app.get("/health")
def health_check() -> Dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else None
    return {
        "status": "ok",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "llm_model": GROQ_MODEL,
        "groq_configured": bool(GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here"),
        "vector_index": manifest,
        "sqlite_ready": SQLITE_DB_PATH.exists(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = get_chain().answer(req.message.strip(), session_id=req.session_id)
        return ChatResponse(
            answer=result["answer"],
            sources=[SourceItem(**s) for s in result["sources"]],
            debug=result["debug"] if req.debug else None,
        )
    except Exception as exc:
        logger.exception("Error in /chat endpoint")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/chat/{session_id}")
def clear_chat(session_id: str) -> Dict[str, str]:
    get_chain().clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/reindex")
def reindex(req: ReindexRequest, x_admin_key: str = Header(default="")) -> Dict[str, Any]:
    """Rebuild all indexes. Requires X-Admin-Key header matching ADMIN_SECRET env var."""
    expected = os.getenv("ADMIN_SECRET", "")
    if expected and x_admin_key != expected:
        raise HTTPException(status_code=403, detail="Forbidden: invalid X-Admin-Key")
    try:
        vector_mgr = VectorStoreManager()
        chunk_count = vector_mgr.build_index(force_reindex=req.force)
        structured = StructuredStore()
        table_counts = structured.build_all()
        return {
            "status": "reindexed",
            "chunks": chunk_count,
            "structured_tables": table_counts,
        }
    except Exception as exc:
        logger.exception("Error in /chat endpoint")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
