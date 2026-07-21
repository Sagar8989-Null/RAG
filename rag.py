"""Stateless retrieval-augmented generation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from ollama import Client

INDEX_DIR = Path(".rag_index")
TOP_K = 3


class BasicRAG:
    """A Level 1 RAG: retrieve chunks, then make one independent LLM request."""

    def __init__(self) -> None:
        try:
            self.vectors = np.load(INDEX_DIR / "vectors.npy")
            self.chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
            config = json.loads((INDEX_DIR / "config.json").read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise RuntimeError("Index not found. Run: python ingest.py") from error

        # Ollama runs locally by default. No API key or external service is used.
        self.client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
        self.model = os.getenv("OLLAMA_MODEL", "phi4-mini:latest")
        self.embedding_model = config["embedding_model"]

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict[str, str]]:
        response = self.client.embed(model=self.embedding_model, input=question)
        query = np.asarray(response["embeddings"][0], dtype=np.float32)
        query /= np.linalg.norm(query)
        scores = self.vectors @ query  # normalized-vector dot product = cosine similarity
        indices = np.argsort(scores)[-top_k:][::-1]
        return [{**self.chunks[i], "score": float(scores[i])} for i in indices]

    def answer(self, question: str) -> tuple[str, list[dict[str, str]]]:
        matches = self.retrieve(question)
        context = "\n\n".join(
            f"[Source: {item['source']}, chunk {item['chunk']}]\n{item['text']}" for item in matches
        )
        prompt = f"""Answer the question using only the context below.
If the context does not contain the answer, say: "I don't know based on the provided documents."
Keep the answer concise and cite the source filename when useful.

Context:
{context}

Question: {question}
"""
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        return response["message"]["content"] or "No answer returned.", matches
