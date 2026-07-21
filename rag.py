"""Level 2 RAG: ChromaDB semantic search with session-only memory."""

from __future__ import annotations

import os

import chromadb
from ollama import Client

CHROMA_DIR = ".chroma"
COLLECTION_NAME = "documents"
TOP_K = 3


class Level2RAG:
    """Retrieves from a vector database and remembers only this app session."""

    def __init__(self) -> None:
        self.client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
        self.model = os.getenv("OLLAMA_MODEL", "phi4-mini:latest")
        self.embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm:l6-v2")
        try:
            self.collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION_NAME)
        except ValueError as error:
            raise RuntimeError("Vector database not found. Run: python3 ingest.py") from error
        self.memory: list[dict[str, str]] = []

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict[str, str]]:
        response = self.client.embed(model=self.embedding_model, input=question)
        result = self.collection.query(query_embeddings=[response["embeddings"][0]], n_results=top_k)
        return [
            {"text": text, **metadata}
            for text, metadata in zip(result["documents"][0], result["metadatas"][0])
        ]

    def answer(self, question: str) -> tuple[str, list[dict[str, str]]]:
        matches = self.retrieve(question)
        context = "\n\n".join(f"[Source: {item['source']}]\n{item['text']}" for item in matches)
        history = "\n".join(f"{turn['role'].title()}: {turn['content']}" for turn in self.memory)
        prompt = f"""Answer the question using only the document context below.
                    If the context does not contain the answer, say: "I don't know based on the provided documents."
                    Use conversation history only to understand follow-up questions.

                    Document context:
                    {context}

                    Conversation history:
                    {history or "(none)"}

                    User: {question}
                    """
        
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        answer = response["message"]["content"] or "No answer returned."
        self.memory.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        return answer, matches
