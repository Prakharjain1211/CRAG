from langchain_core.documents import Document

from app.tools.web_search import web_search
from app.utils.logger import get_logger

logger = get_logger(__name__)


def search_web(state):
    question = state["question"]
    logger.info("Performing web search for question: %s", question)

    results = web_search(question)

    documents = [
        Document(
            page_content=result["content"],
            metadata={
                "source": result["url"],
                "title": result.get("title", ""),
            },
        )
        for result in results
    ]

    logger.info("Web search returned %d results", len(documents))
    return {"web_documents": documents}
