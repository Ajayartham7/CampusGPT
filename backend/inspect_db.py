
import sqlite3

db_path = "vector_db_dir/chroma.sqlite3"

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

print("\n1. Embedding metadata schema:")
cursor.execute("PRAGMA table_info(embedding_metadata)")
print(cursor.fetchall())

print("\n2. Total metadata records:")
cursor.execute("SELECT COUNT(*) FROM embedding_metadata")
print(cursor.fetchone()[0])

print("\n3. Stored document text samples:")
cursor.execute("""
    SELECT key, string_value
    FROM embedding_metadata
    WHERE key = 'chroma:document'
    LIMIT 5
""")

for row in cursor.fetchall():
    print(row)

conn.close()
