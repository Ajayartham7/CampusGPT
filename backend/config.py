"""Central configuration for the CVR College Student Query Assistant backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root (CampusGPT/)
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load environment variables from root .env
load_dotenv(PROJECT_ROOT / ".env")

# Data & storage paths
DATA_DIR = PROJECT_ROOT / "rag_data_clean"
STORAGE_DIR = BACKEND_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma_db"
SQLITE_DB_PATH = STORAGE_DIR / "campus.db"
BM25_INDEX_PATH = STORAGE_DIR / "bm25_index.pkl"
MANIFEST_PATH = STORAGE_DIR / "index_manifest.json"

# Embedding & Vector DB settings
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "cvr_campus_docs")

# Chunking settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Groq LLM settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_ROUTER_MODEL = os.getenv("GROQ_ROUTER_MODEL", "llama-3.1-8b-instant")
COLLEGE_NAME = os.getenv("COLLEGE_NAME", "CVR College of Engineering")
