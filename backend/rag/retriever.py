"""Hybrid retriever combining ChromaDB dense search and BM25 via Reciprocal Rank Fusion."""

import logging
from typing import Any, Dict, List, Optional

from backend.ingestion.vector_store import VectorStoreManager

logger = logging.getLogger("campusgpt.retriever")


class HybridRetriever:
    """Fuses dense vector results and BM25 lexical results using RRF."""

    def __init__(self, store_manager: Optional[VectorStoreManager] = None) -> None:
        self.store = store_manager or VectorStoreManager()

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        doc_type: Optional[str] = None,
        department: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        where: Optional[Dict[str, Any]] = None
        filters: List[Dict[str, Any]] = []
        if doc_type:
            filters.append({"doc_type": doc_type})
        if department and department != "general":
            filters.append({"department": department})
        if len(filters) == 1:
            where = filters[0]
        elif len(filters) > 1:
            where = {"$and": filters}

        vec_hits = self.store.vector_search(query, top_k=top_k * 2, where=where, log_debug=True)
        bm25_hits = self.store.bm25_search(query, top_k=top_k * 2, doc_type=doc_type, log_debug=True)

        # Reciprocal Rank Fusion (k = 60)
        rrf_scores: Dict[str, float] = {}
        chunk_map: Dict[str, Dict[str, Any]] = {}

        for rank, item in enumerate(vec_hits, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
            chunk_map[cid] = item

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
            if cid not in chunk_map:
                chunk_map[cid] = item

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        fused: List[Dict[str, Any]] = []
        for cid in ranked_ids:
            entry = dict(chunk_map[cid])
            entry["rrf_score"] = round(rrf_scores[cid], 5)
            fused.append(entry)

        logger.info("Hybrid RRF '%s' -> %d fused chunks", query, len(fused))
        return fused
