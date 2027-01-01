"""Clean re-index script for ChromaDB, BM25, and SQLite structured store."""

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ingestion.vector_store import VectorStoreManager
from backend.structured.store import StructuredStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or rebuild CampusGPT indexes.")
    parser.add_argument("--force", action="store_true", help="Force clean rebuild of ChromaDB collection.")
    parser.add_argument("--query", type=str, default=None, help="Optional test query to log retrieval debug output.")
    args = parser.parse_args()

    manager = VectorStoreManager()
    chunk_count = manager.build_index(force_reindex=args.force)
    print(f"[Module 1] Indexed {chunk_count} chunks using model '{manager.embedding_model_name}'.")

    structured = StructuredStore()
    counts = structured.build_all()
    print(f"[Module 2] Built SQLite structured store: {counts}")

    if args.query:
        print("\n--- Debug Vector Search ---")
        manager.vector_search(args.query, top_k=5, log_debug=True)
        print("\n--- Debug BM25 Search ---")
        manager.bm25_search(args.query, top_k=5, log_debug=True)


if __name__ == "__main__":
    main()
