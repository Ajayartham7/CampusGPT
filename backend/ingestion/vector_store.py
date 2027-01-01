"""ChromaDB + BM25 indexing and retrieval debug logger."""

import json
import logging
import pickle
import re
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from backend.config import (
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    MANIFEST_PATH,
    STORAGE_DIR,
)
from backend.ingestion.chunker import DocumentChunk, load_and_chunk_documents

logger = logging.getLogger("campusgpt.retrieval")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class VectorStoreManager:
    """Manages ChromaDB dense embeddings and BM25 lexical index without mixing models."""

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self._embedder: Optional[SentenceTransformer] = None
        self._client: Optional[chromadb.PersistentClient] = None
        self._bm25_data: Optional[Dict[str, Any]] = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info("Loading embedding model: %s", self.embedding_model_name)
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    @property
    def client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        return self._client

    def _read_manifest(self) -> Optional[Dict[str, Any]]:
        if MANIFEST_PATH.exists():
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return None

    def _write_manifest(self, chunk_count: int, data_dir: Path = DATA_DIR) -> None:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        # BUG-12 fix: store a combined hash of all source files
        file_hash = self._compute_data_hash(data_dir)
        MANIFEST_PATH.write_text(
            json.dumps(
                {
                    "embedding_model": self.embedding_model_name,
                    "collection_name": self.collection_name,
                    "chunk_count": chunk_count,
                    "data_hash": file_hash,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _compute_data_hash(data_dir: Path) -> str:
        """Return a combined SHA-256 hash of all .txt files in data_dir."""
        h = hashlib.sha256()
        for path in sorted(data_dir.glob("*.txt")):
            h.update(path.read_bytes())
        return h.hexdigest()

    def build_index(self, data_dir: Path = DATA_DIR, force_reindex: bool = False) -> int:
        """Build or rebuild ChromaDB + BM25 indexes. Prevents mixing embedding models."""
        manifest = self._read_manifest()
        model_changed = manifest is not None and manifest.get("embedding_model") != self.embedding_model_name
        # BUG-12 fix: also detect stale index when source files have changed
        current_hash = self._compute_data_hash(data_dir)
        data_changed = manifest is not None and manifest.get("data_hash") != current_hash

        if data_changed and not force_reindex:
            logger.warning(
                "Source data files have changed since last index build. "
                "Re-indexing automatically to avoid stale results."
            )
            force_reindex = True

        if model_changed and not force_reindex:
            raise RuntimeError(
                f"Existing index uses '{manifest.get('embedding_model')}', "
                f"cannot mix with '{self.embedding_model_name}'. Run re-index with force_reindex=True."
            )

        if force_reindex or model_changed:
            try:
                self.client.delete_collection(self.collection_name)
                logger.info("Deleted existing Chroma collection '%s' for clean re-index.", self.collection_name)
            except Exception:
                pass

        chunks: List[DocumentChunk] = load_and_chunk_documents(data_dir=data_dir)
        collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model_name},
        )

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        logger.info("Generating embeddings for %d chunks...", len(chunks))
        embeddings = self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            collection.upsert(
                ids=ids[i : i + batch_size],
                documents=texts[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        # Build and persist BM25 index over the exact same chunks
        tokenized_corpus = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized_corpus)
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump({"bm25": bm25, "ids": ids, "texts": texts, "metadatas": metadatas}, f)
        self._bm25_data = None

        self._write_manifest(len(chunks), data_dir)
        logger.info("Indexed %d chunks into ChromaDB and BM25.", len(chunks))
        return len(chunks)

    def _load_bm25(self) -> Dict[str, Any]:
        if self._bm25_data is None:
            if not BM25_INDEX_PATH.exists():
                raise FileNotFoundError("BM25 index not found. Run ingestion first.")
            with open(BM25_INDEX_PATH, "rb") as f:
                self._bm25_data = pickle.load(f)
        return self._bm25_data

    def vector_search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        log_debug: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run dense vector search against ChromaDB with optional metadata filter."""
        collection = self.client.get_collection(self.collection_name)
        query_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()

        kwargs: Dict[str, Any] = {
            "query_embeddings": query_emb,
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = collection.query(**kwargs)
        results: List[Dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            score = round(1.0 - float(dist), 4)
            results.append({"chunk_id": cid, "text": doc, "metadata": meta, "score": score})

        if log_debug:
            logger.info("Vector search '%s' -> %d hits:", query, len(results))
            for r in results:
                logger.info(
                    "  id=%s | score=%.4f | source=%s | section=%s | dept=%s",
                    r["chunk_id"],
                    r["score"],
                    r["metadata"].get("source_file"),
                    r["metadata"].get("section"),
                    r["metadata"].get("department"),
                )
        return results

    def bm25_search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: Optional[str] = None,
        log_debug: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run lexical BM25 search with optional doc_type pre-filter."""
        data = self._load_bm25()
        bm25_obj: BM25Okapi = data["bm25"]

        # BUG-11 fix: pre-filter candidate indices by doc_type BEFORE scoring
        # so the top_k budget is filled from the correct document type only
        if doc_type:
            candidate_indices = [
                i for i, m in enumerate(data["metadatas"]) if m.get("doc_type") == doc_type
            ]
            if not candidate_indices:
                # Fallback: no matching doc_type, run unfiltered
                candidate_indices = list(range(len(data["metadatas"])))
        else:
            candidate_indices = list(range(len(data["metadatas"])))

        tokenized_query = tokenize(query)
        # Score only the candidate subset
        all_scores = bm25_obj.get_scores(tokenized_query)
        ranked_indices = sorted(candidate_indices, key=lambda i: all_scores[i], reverse=True)

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            if all_scores[idx] <= 0:
                continue
            meta = data["metadatas"][idx]
            results.append(
                {
                    "chunk_id": data["ids"][idx],
                    "text": data["texts"][idx],
                    "metadata": meta,
                    "score": round(float(all_scores[idx]), 4),
                }
            )
            if len(results) >= top_k:
                break

        if log_debug:
            logger.info("BM25 search '%s' -> %d hits:", query, len(results))
            for r in results:
                logger.info(
                    "  id=%s | bm25=%.4f | source=%s | section=%s",
                    r["chunk_id"],
                    r["score"],
                    r["metadata"].get("source_file"),
                    r["metadata"].get("section"),
                )
        return results
