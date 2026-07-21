"""Level 3 agentic RAG over the local ChromaDB document collection."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from ollama import Client

CHROMA_DIR = ".chroma"
COLLECTION_NAME = "documents"
LOG_FILE = Path("logs/agent_runs.jsonl")
TOP_K = 3
MIN_CONFIDENCE = 0.35


class AgenticRAG:
    """Plans retrieval, evaluates evidence, and keeps session-only chat memory."""

    def __init__(self) -> None:
        self.client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
        self.model = os.getenv("OLLAMA_MODEL", "phi4-mini:latest")
        self.embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm:l6-v2")
        try:
            self.collection = chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION_NAME)
        except ValueError as error:
            raise RuntimeError("Vector database not found. Run: python3 ingest.py") from error
        self.memory: list[dict[str, str]] = []
        self.last_run: dict[str, object] = {}

    def _chat(self, prompt: str) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        return response["message"]["content"] or ""

    @staticmethod
    def _json_object(text: str) -> dict[str, object]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group())
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}

    def plan(self, question: str) -> dict[str, object]:
        """Understand the query and choose retrieval methods for each sub-question."""
        raw_plan = self._chat(f"""You are a retrieval planner. Break a user question into at most three
independent document-search sub-queries. Choose whether keyword search is useful for
exact names, codes, dates, or quoted phrases. Return JSON only:
{{"sub_queries": ["..."], "use_keyword": true}}

Question: {question}""")
        data = self._json_object(raw_plan)
        sub_queries = data.get("sub_queries")
        if not isinstance(sub_queries, list) or not all(isinstance(item, str) for item in sub_queries):
            sub_queries = [question]
        sub_queries = [item.strip() for item in sub_queries if item.strip()][:3] or [question]
        return {
            "sub_queries": sub_queries,
            "methods": ["semantic", "keyword"] if data.get("use_keyword", True) else ["semantic"],
        }

    def _semantic_search(self, query: str, top_k: int) -> list[dict[str, object]]:
        embedding = self.client.embed(model=self.embedding_model, input=query)["embeddings"][0]
        result = self.collection.query(
            query_embeddings=[embedding], n_results=top_k, include=["documents", "metadatas", "distances"]
        )
        return [
            {
                "text": text,
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "score": round(1 / (1 + distance), 3),
                "method": "semantic",
            }
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def _keyword_search(self, query: str, top_k: int) -> list[dict[str, object]]:
        terms = set(re.findall(r"\b\w{3,}\b", query.lower()))
        if not terms:
            return []
        stored = self.collection.get(include=["documents", "metadatas"])
        ranked: list[dict[str, object]] = []
        for text, metadata in zip(stored["documents"], stored["metadatas"]):
            score = len(terms & set(re.findall(r"\b\w{3,}\b", text.lower()))) / len(terms)
            if score:
                ranked.append({"text": text, "source": metadata["source"], "chunk": metadata["chunk"], "score": round(score, 3), "method": "keyword"})
        return sorted(ranked, key=lambda item: float(item["score"]), reverse=True)[:top_k]

    @staticmethod
    def _merge(results: list[dict[str, object]]) -> list[dict[str, object]]:
        unique: dict[tuple[object, object], dict[str, object]] = {}
        for item in results:
            key = (item["source"], item["chunk"])
            if key not in unique or float(item["score"]) > float(unique[key]["score"]):
                unique[key] = item
        return sorted(unique.values(), key=lambda item: float(item["score"]), reverse=True)[:TOP_K]

    def retrieve(self, plan: dict[str, object]) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        for query in plan["sub_queries"]:
            results.extend(self._semantic_search(str(query), TOP_K))
            if "keyword" in plan["methods"]:
                results.extend(self._keyword_search(str(query), TOP_K))
        return self._merge(results)

    def _correct_query(self, question: str) -> str:
        revised = self._chat(f"Rewrite this as one concise document-search query. Return only the query.\n{question}")
        return revised.strip() or question

    def _context(self, matches: list[dict[str, object]]) -> str:
        return "\n\n".join(f"[Source: {item['source']}, confidence: {item['score']}]\n{item['text']}" for item in matches)

    def _log(self, record: dict[str, object]) -> None:
        LOG_FILE.parent.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def answer(self, question: str) -> tuple[str, list[dict[str, object]]]:
        plan = self.plan(question)
        matches = self.retrieve(plan)
        confidence = float(matches[0]["score"]) if matches else 0.0
        corrected_query = None

        # Low-confidence evidence triggers a revised semantic retrieval pass.
        if confidence < MIN_CONFIDENCE:
            corrected_query = self._correct_query(question)
            matches = self._merge(matches + self._semantic_search(corrected_query, TOP_K))
            confidence = float(matches[0]["score"]) if matches else 0.0

        history = "\n".join(f"{turn['role'].title()}: {turn['content']}" for turn in self.memory)
        context = self._context(matches)
        draft = self._chat(f"""Answer using only the document context. If it does not answer the question, say:
"I don't know based on the provided documents." Conversation history only clarifies follow-ups.

Context:\n{context}\n\nHistory:\n{history or "(none)"}\n\nQuestion: {question}""")
        review = self._json_object(self._chat(f"""Review this draft against the supplied context. Return JSON only:
{{"sufficient": true, "reason": "short reason"}}. Mark false if it claims unsupported facts.

Context:\n{context}\n\nDraft: {draft}"""))
        sufficient = review.get("sufficient") is True
        answer = draft if sufficient else self._chat(
            f"""Rewrite the draft to contain only facts supported by the context. If unsupported, use the required
unknown-answer sentence.\n\nContext:\n{context}\n\nDraft:\n{draft}"""
        )

        self.memory.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        self.last_run = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "plan": plan,
            "confidence": confidence,
            "corrected_query": corrected_query,
            "review": review,
        }
        self._log({**self.last_run, "event": "answer"})
        return answer, matches

    def record_feedback(self, feedback: str) -> None:
        """Append optional user feedback to the same local agent log."""
        if feedback:
            self._log({"timestamp": datetime.now(timezone.utc).isoformat(), "event": "feedback", "feedback": feedback, "question": self.last_run.get("question")})
