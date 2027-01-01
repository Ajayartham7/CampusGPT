"""Groq LLM synthesis chain with strict grounding and session history."""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from groq import Groq

from backend.config import COLLEGE_NAME, GROQ_API_KEY, GROQ_MODEL, GROQ_ROUTER_MODEL
from backend.rag.retriever import HybridRetriever
from backend.rag.router import QueryRouter

logger = logging.getLogger("campusgpt.chain")

REWRITE_SYSTEM_PROMPT = """You are a query contextualizer for a college assistant.
Given the recent conversation history and the user's latest follow-up message, rewrite the latest message into a clear, standalone question that includes any missing subject, department, year, or entity from the conversation history.
- If the latest message is already standalone, return it unchanged.
- Do NOT answer the question. Output ONLY the rewritten standalone question."""

SYSTEM_PROMPT = f"""You are the official Student Query Assistant for {COLLEGE_NAME} (EAMCET Code: CVRH).
Your job is to answer student, parent, and faculty questions accurately using ONLY the provided context.

STRICT GROUNDING RULES:
1. Base every fact, number, name, email, phone, fee, route, and placement figure strictly on the provided context.
2. If the context does not contain the answer (for example, class timetables, section schedules, room numbers, faculty cabin numbers, or unextracted PDFs), clearly state:
   "I don't have that information in the CVR College knowledge base." Do NOT guess, extrapolate, or invent details.
3. For structured data (bus routes, placement tables, course intakes, committee lists), present the exact numbers and details clearly using concise Markdown formatting or tables.
4. Keep answers helpful, concise, and student-friendly."""


class CampusRAGChain:
    """End-to-end Routed Hybrid RAG + Groq synthesis pipeline."""

    # BUG-13 fix: session TTL and max count to prevent unbounded memory growth
    SESSION_TTL_SECONDS = 2 * 60 * 60   # 2 hours
    MAX_SESSIONS = 500
    # BUG-14 fix: rough token budget for context (chars / 4 ≈ tokens)
    MAX_CONTEXT_CHARS = 20_000

    def __init__(
        self,
        router: Optional[QueryRouter] = None,
        retriever: Optional[HybridRetriever] = None,
        groq_api_key: str = GROQ_API_KEY,
        model_name: str = GROQ_MODEL,
        router_model_name: str = GROQ_ROUTER_MODEL,
    ) -> None:
        self.router = router or QueryRouter()
        self.retriever = retriever or HybridRetriever()
        self.model_name = model_name
        self.router_model_name = router_model_name
        self.client = Groq(api_key=groq_api_key) if groq_api_key else None
        # BUG-13 fix: store (messages_list, last_access_timestamp) per session
        self._sessions: Dict[str, Tuple[List[Dict[str, str]], float]] = {}

    def _get_session(self, session_id: str) -> List[Dict[str, str]]:
        """Return session history and update its timestamp. Evict expired sessions."""
        now = time.time()
        # Evict expired sessions
        expired = [sid for sid, (_, ts) in self._sessions.items()
                   if now - ts > self.SESSION_TTL_SECONDS]
        for sid in expired:
            del self._sessions[sid]
        # Evict oldest sessions if over the cap
        if len(self._sessions) >= self.MAX_SESSIONS and session_id not in self._sessions:
            oldest = min(self._sessions, key=lambda sid: self._sessions[sid][1])
            del self._sessions[oldest]
        msgs, _ = self._sessions.get(session_id, ([], 0))
        self._sessions[session_id] = (msgs, now)
        return msgs

    def clear_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _contextualize_query(self, query: str, history_snapshot: List[Dict[str, str]]) -> str:
        """Rewrite an elliptical follow-up into a standalone query using chat history."""
        if not history_snapshot or not self.client:
            return query

        history_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content'][:400]}" for m in history_snapshot
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.router_model_name,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Conversation History:\n{history_text}\n\nLatest Message: {query}",
                    },
                ],
                temperature=0.0,
                max_tokens=128,
            )
            rewritten = (resp.choices[0].message.content or "").strip()
            if rewritten:
                logger.info("Contextualized '%s' -> '%s'", query, rewritten)
                return rewritten
        except Exception as exc:
            logger.warning("Query contextualization failed, using original query: %s", exc)
        return query

    def answer(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        history = self._get_session(session_id)
        history_snapshot = history[-6:]  # keep last 3 turns
        standalone_query = self._contextualize_query(query, history_snapshot)

        plan = self.router.route(standalone_query)

        rag_hits: List[Dict[str, Any]] = []
        if plan.use_rag:
            rag_hits = self.retriever.retrieve(
                query=standalone_query,
                top_k=5,
                doc_type=plan.doc_type_hint,
            )
            # Fallback to unfiltered search if doc_type filter returned too few hits
            if len(rag_hits) < 2 and plan.doc_type_hint:
                rag_hits = self.retriever.retrieve(query=standalone_query, top_k=5)

        context_parts: List[str] = []
        if plan.structured_context:
            context_parts.append(plan.structured_context)
        if rag_hits:
            doc_texts = [f"[Chunk {h['chunk_id']}]\n{h['text']}" for h in rag_hits]
            context_parts.append("RETRIEVED DOCUMENT CHUNKS:\n" + "\n\n".join(doc_texts))

        full_context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."

        # BUG-14 fix: truncate context to MAX_CONTEXT_CHARS to avoid overflowing the LLM window
        if len(full_context) > self.MAX_CONTEXT_CHARS:
            full_context = full_context[:self.MAX_CONTEXT_CHARS] + "\n\n[Context truncated to fit model window]"

        # Collect deduplicated sources for frontend pills
        sources: List[Dict[str, str]] = []
        seen_sources = set()
        for src in plan.structured_sources:
            key = (src["source"], src.get("section", ""))
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append(src)
        for hit in rag_hits:
            meta = hit.get("metadata", {})
            key = (meta.get("source", "Document"), meta.get("section", ""))
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append({"source": key[0], "section": key[1]})

        if not self.client:
            raise RuntimeError("GROQ_API_KEY is not configured in .env")

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history_snapshot)
        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{full_context}\n\nStudent Question: {query}",
            }
        )

        completion = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.1,
            max_tokens=1024,
        )
        answer_text = completion.choices[0].message.content or ""

        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer_text})

        return {
            "answer": answer_text,
            "sources": sources[:6],
            "debug": {
                "intent": plan.intent,
                "rewritten_query": standalone_query,
                "has_structured_context": bool(plan.structured_context),
                "rag_chunk_ids": [h["chunk_id"] for h in rag_hits],
            },
        }
