"""
process_documents.py

Extracts text from PDFs, chunks by logical sections, and outputs
capstone_data.json for use by load_embeddings.py.

Usage:
    1. Set DOCUMENTS_DIR to the folder containing your PDFs
    2. Run: python process_documents.py
    3. Check capstone_data.json was created
"""

import os
import json
import re

# PyMuPDF imported as fitz
import fitz
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv(override=True)

# ============================================================
# path to the folder containing PDFs
# ============================================================
DOCUMENTS_DIR = "./documents"  # TO SET
OUTPUT_FILE = "capstone_data_test.json"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = "text-embedding-3-small"

def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file, page by page."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            pages.append({
                "page_num": page_num + 1,
                "text": text.strip()
            })
    doc.close()
    return pages

# ========================================
# Chunking
# ========================================
def chunk_by_sections(pages, source_file):
    """
    Split page text into chunks by section headings.

    Heuristic: lines that are ALL CAPS (or mostly caps with numbers/symbols),
    short (< 80 chars), and on their own line are likely section headings.
    Also catches patterns like "1 — TITLE" or "Step 1 — Title".

    Falls back to page-level chunking if no headings are found.
    """
    # Combine all pages into one text, tracking page boundaries
    full_text = ""
    for page in pages:
        full_text += page["text"] + "\n\n"

    # Patterns that indicate section headings in the uploaded docs
    heading_patterns = [
        # "1 — THREE-TIER ARCHITECTURE" style (numbered + dash + caps)
        r'^(\d+\s*[—–-]\s*[A-Z][A-Z\s\-—–:&/]+)$',
        # "Problem 01 — Massive Traffic" style
        r'^(Problem\s+\d+\s*[—–-].+)$',
        # "RDS Setup" / "DocumentDB Setup" / "Initial VPC Configuration" style
        r'^([A-Z][A-Za-z\s+&/]+(?:Setup|Configuration|Planning|Access|Management|Installation))$',
        # "Setting up SSM" / "Setup NAT Gateway" style
        r'^((?:Setting up|Setup|Configure|Create|Install)\s+.+)$',
        # Section headers like "Subnet Planning", "Making Subnets Public"
        r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4})$',
        # ALL CAPS headers: "SOLUTION — VIRTUAL WAITING ROOM"
        r'^([A-Z][A-Z\s—–\-:]+)$',
    ]

    # Find all heading positions
    headings = []
    for line_match in re.finditer(r'^(.+)$', full_text, re.MULTILINE):
        line = line_match.group(1).strip()
        if len(line) < 5 or len(line) > 120:
            continue
        for pattern in heading_patterns:
            if re.match(pattern, line):
                headings.append({
                    "title": line,
                    "start": line_match.start()
                })
                break

    # Deduplicate headings that are very close together (within 5 chars)
    deduped = []
    for h in headings:
        if not deduped or h["start"] - deduped[-1]["start"] > 5:
            deduped.append(h)
    headings = deduped

    chunks = []

    if len(headings) >= 2:
        # Chunk by sections
        for i, heading in enumerate(headings):
            start = heading["start"]
            end = headings[i + 1]["start"] if i + 1 < len(headings) else len(full_text)
            section_text = full_text[start:end].strip()

            # Skip very short sections (likely just a heading with no content)
            if len(section_text) < 50:
                continue

            chunks.append({
                "source_file": source_file,
                "section_title": heading["title"].strip(),
                "content": section_text,
                "content_type": "text"
            })
    else:
        # Fallback: chunk by page
        for page in pages:
            if len(page["text"]) < 50:
                continue
            chunks.append({
                "source_file": source_file,
                "section_title": f"Page {page['page_num']}",
                "content": page["text"],
                "content_type": "text"
            })

    return chunks


# ========================================
# Semantic Chunking
# ========================================
def cosine_similarity(A, B):
    return (A @ B) / (np.linalg.norm(A) * np.linalg.norm(B))

# one page at a time
def split_into_sentences(text):
    parts = re.split(r'\n\n+', text)
    return [p.strip() for p in parts if len(p.strip()) > 20]

def embed_sentences(sentences):
    # Returns a list of objects with an embedding attribute
    response = client.embeddings.create(
        model=MODEL,
        input=sentences
    )
    return response.data

def build_chunks(sentences, threshold=0.5):
    response_data = embed_sentences(sentences)
    embeddings = [item.embedding for item in response_data]
    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = cosine_similarity(
            np.array(embeddings[i]),
            np.array(embeddings[i-1])
        )
        if similarity > threshold:
            current_chunk.append(sentences[i])
        else:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i]]

    # last chunk
    chunks.append(" ".join(current_chunk))
    return chunks


def process_all_documents(documents_dir):
    """Process all PDFs in the given directory."""
    all_chunks = []

    if not os.path.exists(documents_dir):
        print(f"Error: Directory '{documents_dir}' does not exist.")
        print(f"Create it and add your PDF files, then run again.")
        return all_chunks

    pdf_files = [f for f in os.listdir(documents_dir) if f.lower().endswith('.pdf')]

    if not pdf_files:
        print(f"No PDF files found in '{documents_dir}'.")
        return all_chunks

    print(f"Found {len(pdf_files)} PDF(s) to process.\n")

    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(documents_dir, pdf_file)
        print(f"Processing: {pdf_file}")

        # Extract text
        pages = extract_text_from_pdf(pdf_path)
        print(f"  Extracted {len(pages)} pages of text")

        # Chunk by sections
        # chunks = chunk_by_sections(pages, pdf_file)
        # print(f"  Created {len(chunks)} chunks")

        # Semantic chunking option
        all_sentences = []
        for page in pages:
            all_sentences.extend(split_into_sentences(page["text"]))

        raw_chunks = build_chunks(all_sentences)
        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            chunks.append({
                "source_file": pdf_file,
                "section_title": f"Chunk {i + 1}",
                "content": chunk_text,
                "content_type": "text"
            })

        for chunk in chunks:
            print(f"    - {chunk['section_title'][:60]}")

        all_chunks.extend(chunks)
        print()

    return all_chunks


def main():
    print("=" * 60)
    print("Capstone Bot — Document Processor")
    print("=" * 60)
    print(f"\nSource directory: {DOCUMENTS_DIR}")
    print(f"Output file: {OUTPUT_FILE}\n")

    chunks = process_all_documents(DOCUMENTS_DIR)

    if not chunks:
        print("No chunks to save. Exiting.")
        return

    # Save to JSON
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(chunks, f, indent=2)

    print(f"Saved {len(chunks)} chunks to {OUTPUT_FILE}")
    print(f"\nNext steps:")
    print(f"  1. Review {OUTPUT_FILE} to check the chunking looks right")
    print(f"  2. Run: python setup_db.py")
    print(f"  3. Run: python load_embeddings.py")


if __name__ == "__main__":
    main()