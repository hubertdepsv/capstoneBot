import os
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_db_connection():
    """Create and return a database connection"""
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", 5432),
        user=os.getenv("PG_USER", "hubertdeparseval"),
        database=os.getenv("PG_DATABASE", "capstone_bot")
    )
    return conn

def search_similar_chunks(query, top_k=5):
    """
    Search for chunks similar to the given query

    Args:
        query (str): Natural language search query
        top_k (int): Number of top results to return

    Returns:
        list: List of dictionaries containing chunk information
    """
    # Generate embedding for the query
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query]
    )
    query_embedding = response.data[0].embedding

    # Connect to database and search
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        # Use cosine similarity to find most similar chapters
        cursor.execute("""
            SELECT section_title, content,
                   embedding <=> %s::vector as distance
            FROM capstone_chunks
            ORDER BY distance
            LIMIT %s
        """, (query_embedding, top_k))

        results = []
        for row in cursor.fetchall():
            results.append({
                'section_title': row[0],
                'content': row[1],
                'similarity_score': 1 - row[2]
            })

        return results

    except Exception as e:
        print(f"Error searching database: {e}")
        return []

    finally:
        cursor.close()
        conn.close()


if __name__ == "__main__":
    # Test the search functionality
    print("Testing chunk search functionality...")

    test_query = "n-Tier architecture"
    print(f"\nSearching for: '{test_query}'")

    results = search_similar_chunks(test_query, top_k=3)

    if results:
        print(f"\nFound {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['section_title']}")
            print(f"   Similarity: {result['similarity_score']:.3f}")
    else:
        print("No results found.")