import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv("PG_HOST", "localhost"),
    port=os.getenv("PG_PORT", 5432),
    user=os.getenv("PG_USER", "hubertdeparseval"),
    database=os.getenv("PG_DATABASE", "capstone_bot")
)

cur = conn.cursor()

try:
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS capstone_chunks (
            id SERIAL PRIMARY KEY,
            source_file TEXT NOT NULL,
            section_title TEXT NOT NULL,
            content TEXT NOT NULL,
            content_type TEXT NOT NULL DEFAULT 'text',
            embedding vector(1536)
        );
    """)
    conn.commit()
    print("Database setup complete!")
    print("Table 'capstone_chunks' is ready.")
except Exception as e:
    print("Error during setup:", e)
finally:
    cur.close()
    conn.close()