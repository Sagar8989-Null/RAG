"""Terminal interface for Level 2 RAG."""

from rag import Level2RAG


def main() -> None:
    rag = Level2RAG()
    print("Level 2 RAG is ready. Memory lasts only for this run. Type 'exit' to quit.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer, _ = rag.answer(question)
        print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
