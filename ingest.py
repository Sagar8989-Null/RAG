"""Build a tiny persistent vector index from files in ./data."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from ollama import Client
from pypdf import PdfReader

DATA_DIR = Path("data")
INDEX_DIR = Path(".rag_index")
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
    chunks: list[dict[str, str]] = []
    for document in documents:
        for number, text in enumerate(chunk_text(read_document(document))):
            chunks.append({"source": str(document), "chunk": str(number), "text": text})

    if not chunks:
        raise SystemExit("No readable .txt, .md, or .pdf content found in data/.")

    print(f"Embedding {len(chunks)} chunks from {len(documents)} document(s)...")
    client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    response = client.embed(model=EMBEDDING_MODEL, input=[item["text"] for item in chunks])
    vectors = np.asarray(response["embeddings"], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", np.asarray(vectors, dtype=np.float32))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    (INDEX_DIR / "config.json").write_text(json.dumps({"embedding_model": EMBEDDING_MODEL}), encoding="utf-8")
    print(f"Index saved to {INDEX_DIR}/")


if __name__ == "__main__":
    main()
