"""Terminal interface for Level 3 agentic RAG."""

from rag import AgenticRAG


def main() -> None:
    rag = AgenticRAG()
    print("Level 3 Agentic RAG is ready. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer, sources = rag.answer(question)
        print(f"\nAnswer: {answer}")
        print(f"Confidence: {rag.last_run['confidence']:.2f}")
        print("Sources:", ", ".join(sorted({str(item['source']) for item in sources})) or "none")
        feedback = input("Helpful? Enter feedback or press Enter to continue: ").strip()
        rag.record_feedback(feedback)


if __name__ == "__main__":
    main()
