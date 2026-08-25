import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.retriever import get_retriever


def main():
    retriever = get_retriever()
    question = input("Retrieval test question: ")
    documents = retriever.invoke(question)

    print(f"\nRetrieved {len(documents)} documents:\n")
    for i, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")
        preview = document.page_content[:200].replace("\n", " ")
        print(f"[{i}] {source}")
        print(f"    {preview}\n")


if __name__ == "__main__":
    main()
