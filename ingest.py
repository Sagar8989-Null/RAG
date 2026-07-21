"""Build the Level 3 agentic RAG ChromaDB vector database from files in ./data."""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from ollama import Client
from pypdf import PdfReader
from chromadb.errors import NotFoundError

DATA_DIR = Path("data")
CHROMA_DIR = ".chroma"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm:l6-v2")
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def read_document(path: Path) -> str:
    """Read a supported document into plain text."""
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [text[start : start + CHUNK_SIZE] for start in range(0, len(text), step)]


def main() -> None:
    if not DATA_DIR.exists():
        raise SystemExit("Create a data/ folder and add .txt, .md, or .pdf documents first.")

    documents = [p for p in DATA_DIR.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]
    chunks: list[dict[str, object]] = []
    for document in documents:
        for number, text in enumerate(chunk_text(read_document(document))):
            chunks.append({"source": str(document), "chunk": number, "text": text})

    if not chunks:
        raise SystemExit("No readable .txt, .md, or .pdf content found in data/.")

    print(f"Embedding {len(chunks)} chunks from {len(documents)} document(s)...")
    client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    response = client.embed(model=EMBEDDING_MODEL, input=[item["text"] for item in chunks])
    database = chromadb.PersistentClient(path=CHROMA_DIR)
    
    # try:
    #     database.delete_collection(COLLECTION_NAME)
    # except ValueError:
    #     pass

    try:
        database.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        print(f"Collection '{COLLECTION_NAME}' does not exist, creating it.")
    
    collection = database.create_collection(COLLECTION_NAME)
    collection.add(
        ids=[f"chunk-{number}" for number in range(len(chunks))],
        documents=[str(item["text"]) for item in chunks],
        metadatas=[{"source": str(item["source"]), "chunk": int(item["chunk"])} for item in chunks],
        embeddings=response["embeddings"],
    )
    print(f"Vector database saved to {CHROMA_DIR}/")


if __name__ == "__main__":
    main()
