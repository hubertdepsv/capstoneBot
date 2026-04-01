import os
import json
from openai import OpenAI
from openai.types import embedding
import psycopg2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def load_capstone_data():
    """Load processed capstone data from JSON file."""
    with open('capstone_data.json', 'r') as file:
        return json.load(file)

def generate_embeddings(batch_size=100):
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", 5432),
        user=os.getenv("PG_USER", "hubertdeparseval"),
        database=os.getenv("PG_DATABASE", "capstone_bot")
    )
    cursor = conn.cursor()

    try:
        chunks = load_capstone_data()
        print(f"Loaded {len(chunks)} chunks to embed.\n")

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # The content we embed: section title + content for better retrieval
            batch_texts = [
                f"{chunk['section_title']}: {chunk['content']}"
                for chunk in batch
            ]

            # Create embeddings for the batch
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch_texts
            )

            # Store each embedding with its metadata
            for j, embedding_data in enumerate(response.data):
                chunk = batch[j]
                embedding = embedding_data.embedding

                cursor.execute(
                    """INSERT INTO capstone_chunks
                       (source_file, section_title, content, content_type, embedding)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (chunk['source_file'], chunk['section_title'],
                     chunk['content'], chunk['content_type'], embedding)
                )
                print(f"Stored: {chunk['source_file']} — {chunk['section_title'][:50]}...")

            batch_num = i // batch_size + 1
            total_batches = (len(chunks) + batch_size - 1) // batch_size
            print(f"Processed batch {batch_num}/{total_batches}\n")

        conn.commit()
        print("All embeddings stored successfully!")

    except Exception as e:
        print("Error generating embeddings:", e)

    finally:
        cursor.close()
        conn.close()

if __name__ == "__main__":
    generate_embeddings()