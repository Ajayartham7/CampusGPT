
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Project paths
BASE_DIR = Path(__file__).parent
VECTOR_DB_DIR = str(BASE_DIR / "vector_db_dir")

OUTPUT_FILE = BASE_DIR / "all_chunks.txt"

# Load the same embedding model used during vectorization
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Connect to existing ChromaDB
vectorstore = Chroma(
    persist_directory=VECTOR_DB_DIR,
    embedding_function=embeddings
)

# Retrieve all stored chunks
data = vectorstore.get(
    include=["documents", "metadatas"]
)

# Export all chunks into one text file
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    file.write("CVR COLLEGE KNOWLEDGE ASSISTANT\n")
    file.write("COMPLETE VECTOR DATABASE CHUNKS\n")
    file.write("=" * 80 + "\n\n")

    total_chunks = len(data["ids"])

    file.write(f"TOTAL CHUNKS: {total_chunks}\n\n")

    for i in range(total_chunks):

        file.write("=" * 80 + "\n")
        file.write(f"CHUNK NUMBER: {i + 1}\n")
        file.write(f"CHUNK ID: {data['ids'][i]}\n")
        file.write(f"METADATA: {data['metadatas'][i]}\n")
        file.write("-" * 80 + "\n")

        file.write(data["documents"][i] or "[EMPTY DOCUMENT]")
        file.write("\n\n")

print(f"Successfully exported {total_chunks} chunks!")
print(f"File saved at: {OUTPUT_FILE}")
