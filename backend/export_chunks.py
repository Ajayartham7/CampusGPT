
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "vector_db_dir" / "chroma.sqlite3"
OUTPUT_FILE = BASE_DIR / "all_chunks.txt"

# Open database in read-only mode
conn = sqlite3.connect(
    f"file:{DB_PATH.as_posix()}?mode=ro",
    uri=True
)

cursor = conn.cursor()

# Retrieve all stored document chunks
cursor.execute("""
    SELECT id, string_value
    FROM embedding_metadata
    WHERE key = 'chroma:document'
    ORDER BY id
""")

documents = cursor.fetchall()

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    file.write("CVR COLLEGE KNOWLEDGE ASSISTANT\n")
    file.write("COMPLETE CHROMADB DOCUMENT CHUNKS\n")
    file.write("=" * 100 + "\n\n")

    file.write(f"TOTAL CHUNKS FOUND: {len(documents)}\n\n")

    for index, (record_id, content) in enumerate(documents, start=1):

        # Retrieve metadata belonging to this chunk
        cursor.execute("""
            SELECT key, string_value, int_value, float_value, bool_value
            FROM embedding_metadata
            WHERE id = ?
            AND key != 'chroma:document'
        """, (record_id,))

        metadata_rows = cursor.fetchall()

        file.write("=" * 100 + "\n")
        file.write(f"CHUNK NUMBER: {index}\n")
        file.write(f"INTERNAL RECORD ID: {record_id}\n")
        file.write("-" * 100 + "\n")

        file.write("METADATA:\n")

        for key, string_val, int_val, float_val, bool_val in metadata_rows:
            value = next(
                (v for v in (string_val, int_val, float_val, bool_val)
                 if v is not None),
                None
            )
            file.write(f"{key}: {value}\n")

        file.write("\nDOCUMENT CONTENT:\n")
        file.write(content or "[EMPTY DOCUMENT]")
        file.write("\n\n")

conn.close()

print("=" * 60)
print("EXPORT COMPLETED")
print("=" * 60)
print("Total chunks exported:", len(documents))
print("Output file:", OUTPUT_FILE)
print("File exists:", OUTPUT_FILE.exists())
