"""Terminal interface for the basic stateless RAG."""

from rag import BasicRAG


def main() -> None:
    rag = BasicRAG()
    print("Basic RAG is ready. Type 'exit' to quit. (No conversation memory is kept.)")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer, sources = rag.answer(question)
        print(f"\nAnswer: {answer}")
        print("Retrieved:", ", ".join(sorted({item["source"] for item in sources})))


if __name__ == "__main__":
    main()
