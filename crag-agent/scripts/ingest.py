import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.retrieval.vectorstore import create_vectorstore, load_documents, split_documents


def main():
    documents = load_documents(settings.DOCUMENTS_DIR)
    print(f"Loaded {len(documents)} documents")

    if not documents:
        print("No PDF documents found. Add PDFs to data/documents/ first.")
        return

    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    create_vectorstore(chunks)
    print("Vector store created successfully")


if __name__ == "__main__":
    main()
