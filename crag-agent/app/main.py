from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="Corrective RAG API",
    version="1.0.0",
)

app.include_router(router, prefix="/api")


if __name__ == "__main__":
    from app.graph.graph import graph

    question = input("Ask a question: ")
    result = graph.invoke(
        {
            "question": question,
            "documents": [],
            "web_documents": [],
            "documents_relevant": False,
            "web_search_required": False,
            "answer": "",
        }
    )
    print("\nAnswer:")
    print(result["answer"])
