"""
Production-ready RAG conversation chain for CampusGPT.

Key improvements:
  1. Always normalizes & spell-corrects user queries before retrieval (even on
     Turn 1, fixing typos like "Princpal" -> "Principal" before BM25 & Chroma).
  2. Hybrid BM25 (exact keyword/acronym) + Chroma similarity retrieval via
     EnsembleRetriever (removes MMR diversity penalty on clean section chunks),
     with automatic fallback if rank-bm25 is not installed.
  3. Clean source headers without `Context 1` labels + strict readability rules
     (no raw `<br>` HTML, no `【Context N】` tags, scannable bullets/headings).
  4. Windowed, bounded per-session chat history with refusal-poisoning filter.
  5. Startup validation for GROQ_API_KEY and non-empty vector store.
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover - fallback if unavailable
    EnsembleRetriever = None

logger = logging.getLogger(__name__)

# ── 1. ENVIRONMENT CONFIGURATION ─────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR.parent / ".env")
load_dotenv(BASE_DIR / ".env")

VECTOR_DB_DIR = BASE_DIR / "vector_db_dir"
COLLEGE_NAME = os.getenv("COLLEGE_NAME", "CVR College of Engineering")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-mpnet-base-v2",
)
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
REWRITE_MODEL = os.getenv("GROQ_REWRITE_MODEL", LLM_MODEL)

# Retrieval & memory tuning
DENSE_K = 6
BM25_K = 6
FINAL_TOP_K = 6
MAX_HISTORY_MESSAGES = 6   # Keep last 3 user + 3 assistant turns
MAX_SESSIONS = 500         # LRU cap to prevent unbounded RAM growth

REFUSAL_MARKERS = (
    "do not contain this information",
    "don't contain this information",
    "not available in the provided",
    "not included in the retrieved",
)


# ── 2. WINDOWED, BOUNDED CONVERSATION HISTORY ────────────────────────────────

class WindowedChatMessageHistory(InMemoryChatMessageHistory):
    """In-memory chat history capped to the most recent N messages."""

    max_messages: int = MAX_HISTORY_MESSAGES

    def add_message(self, message: BaseMessage) -> None:
        super().add_message(message)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]


_session_store: OrderedDict[str, WindowedChatMessageHistory] = OrderedDict()


def get_session_history(session_id: str) -> WindowedChatMessageHistory:
    if session_id in _session_store:
        _session_store.move_to_end(session_id)
        return _session_store[session_id]

    if len(_session_store) >= MAX_SESSIONS:
        _session_store.popitem(last=False)

    history = WindowedChatMessageHistory(max_messages=MAX_HISTORY_MESSAGES)
    _session_store[session_id] = history
    return history


def clear_session_history(session_id: str) -> None:
    """Allow API endpoints to reset a specific session cleanly."""
    _session_store.pop(session_id, None)


def _filter_history_for_rewrite(chat_history: list[BaseMessage]) -> list[BaseMessage]:
    """Drop prior refusal replies so they never bias follow-up retrieval."""
    filtered: list[BaseMessage] = []
    for msg in chat_history[-MAX_HISTORY_MESSAGES:]:
        content_lower = (msg.content or "").lower()
        if msg.type == "ai" and any(marker in content_lower for marker in REFUSAL_MARKERS):
            continue
        filtered.append(msg)
    return filtered


# ── 3. VECTOR STORE & HYBRID RETRIEVER ───────────────────────────────────────

def _validate_environment() -> None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is missing or unset. Set it in .env before starting the server."
        )


def setup_vectorstore() -> Chroma:
    if not VECTOR_DB_DIR.exists():
        raise RuntimeError(
            f"Vector database directory not found at {VECTOR_DB_DIR}. "
            "Run 'python vectorize_documents.py' first."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=embeddings,
    )

    chunk_count = vectorstore._collection.count()
    if chunk_count == 0:
        raise RuntimeError(
            f"Vector store at {VECTOR_DB_DIR} is empty (0 chunks). "
            "Run 'python vectorize_documents.py' to index your documents."
        )

    logger.info(
        "Loaded ChromaDB with %d chunks using model '%s'",
        chunk_count,
        EMBEDDING_MODEL,
    )
    return vectorstore


def _build_hybrid_retriever(vectorstore: Chroma):
    """
    Combine Chroma similarity search with BM25 exact-keyword retrieval.
    Falls back cleanly to Chroma similarity if rank-bm25 is not installed.
    """
    dense_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": DENSE_K},
    )

    if EnsembleRetriever is None:
        logger.warning("EnsembleRetriever unavailable; using Chroma similarity only.")
        return dense_retriever

    raw = vectorstore.get(include=["documents", "metadatas"])
    documents = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw.get("documents", []), raw.get("metadatas", []))
        if text
    ]

    if not documents:
        return dense_retriever

    try:
        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = BM25_K
    except ImportError:
        logger.warning(
            "rank-bm25 is not installed (run 'pip install rank-bm25'). "
            "Falling back to Chroma similarity retrieval."
        )
        return dense_retriever

    logger.info("Initialized hybrid retriever (BM25 + Chroma similarity).")
    return EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.45, 0.55],
    )


def _dedupe_and_limit(docs: list[Document], limit: int = FINAL_TOP_K) -> list[Document]:
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in docs:
        key = doc.page_content.strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(doc)
        if len(unique) >= limit:
            break
    return unique


# ── 4. FORMAT RETRIEVED DOCUMENTS ────────────────────────────────────────────

def format_docs(docs: list[Document]) -> str:
    """
    Pass clean document text without numbered `Context N` labels so the LLM
    does not leak internal markers like `【Context 1】` into user replies.
    """
    return "\n\n---\n\n".join(doc.page_content.strip() for doc in docs if doc.page_content)


def extract_sources(docs: list[Document]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    sources: list[dict[str, Any]] = []
    for doc in docs:
        source = str(doc.metadata.get("source", "unknown"))
        section = str(doc.metadata.get("section", ""))
        key = (source, section)
        if key not in seen:
            seen.add(key)
            sources.append({"source": source, "section": section})
    return sources


# ── 5. CREATE RAG CONVERSATION CHAIN ─────────────────────────────────────────

def create_chain():
    _validate_environment()
    vectorstore = setup_vectorstore()
    retriever = _build_hybrid_retriever(vectorstore)

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
    )
    rewrite_llm = (
        llm
        if REWRITE_MODEL == LLM_MODEL
        else ChatGroq(model=REWRITE_MODEL, temperature=0)
    )

    # Always run query normalization so Turn-1 typos ("Princpal", "placments")
    # are corrected before hitting BM25 and Chroma.
    normalize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            f"You rewrite user questions for a {COLLEGE_NAME} search engine.\n"
            "Rules:\n"
            "- Fix spelling mistakes and typos (e.g., 'Princpal' -> 'Principal', 'placments' -> 'placements').\n"
            "- Resolve pronouns ('he', 'she', 'they', 'it', 'that branch') using chat history if present.\n"
            f"- Keep the query concise and focused on {COLLEGE_NAME}.\n"
            "- Do NOT answer the question. Output ONLY the cleaned standalone question.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    normalize_chain = normalize_prompt | rewrite_llm | StrOutputParser()

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            f"""You are the official AI Knowledge Assistant for {COLLEGE_NAME}.

Answer the user's question accurately using ONLY the provided college documents below.

Accuracy Rules:
- Ground every fact in the provided documents. Never invent names, numbers, emails, fees, or policies.
- Pay close attention to dates and roles (for example, distinguish the current Principal since 2022 from former Principals, and distinguish placement years).
- If the user asks for a list (courses, HODs, facilities, bus routes), include all matching entries found in the documents.
- If the answer is genuinely not present in the documents, clearly state that the available college documents do not contain that information.

Formatting & Readability Rules (STRICT):
- Write in clean, easy-to-read Markdown using short paragraphs, bold labels, and bullet points.
- NEVER output raw HTML tags such as `<br>`, `<b>`, or `<ul>`.
- NEVER output internal citation tags like `【Context 1】`, `[Context 2]`, or `Context 1`.
- Prefer clean bullet lists over tables. Only use a simple Markdown table when comparing 3 or more structured items, and keep every table cell on a single line (no `<br>` or bullet lists inside table cells).
- Start directly with the answer—do not repeat the user's question.

College Documents:
{{context}}
""",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    answer_chain = answer_prompt | llm | StrOutputParser()

    def retrieve_documents(inputs: dict[str, Any]) -> dict[str, Any]:
        raw_question = inputs["question"].strip()
        chat_history = inputs.get("chat_history", [])
        clean_history = _filter_history_for_rewrite(chat_history)

        try:
            standalone_question = normalize_chain.invoke({
                "question": raw_question,
                "chat_history": clean_history,
            }).strip() or raw_question
        except Exception:
            logger.warning("Query normalization failed; using raw question.")
            standalone_question = raw_question

        logger.info("Search query: %r -> %r", raw_question, standalone_question)

        raw_docs = retriever.invoke(standalone_question)
        docs = _dedupe_and_limit(raw_docs, limit=FINAL_TOP_K)
        context = format_docs(docs)

        return {
            "question": standalone_question,
            "chat_history": clean_history,
            "context": context,
            "source_documents": docs,
        }

    def generate_answer(inputs: dict[str, Any]) -> dict[str, Any]:
        answer = answer_chain.invoke({
            "question": inputs["question"],
            "chat_history": inputs["chat_history"],
            "context": inputs["context"],
        })
        docs = inputs["source_documents"]
        return {
            "answer": answer,
            "source_documents": docs,
            "sources": extract_sources(docs),
        }

    rag_chain = (
        RunnableLambda(retrieve_documents)
        | RunnableLambda(generate_answer)
    )

    conversational_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return conversational_chain