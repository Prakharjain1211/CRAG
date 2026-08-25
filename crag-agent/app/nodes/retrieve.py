from app.retrieval.retriever import get_retriever
from app.utils.logger import get_logger

logger = get_logger(__name__)

retriever = get_retriever()


def retrieve_documents(state):
    question = state["question"]
    logger.info("Retrieving documents for question: %s", question)
    documents = retriever.invoke(question)
    logger.info("Retrieved %d documents", len(documents))
    return {
        "documents": documents,
        "documents_relevant": False,
        "web_search_required": False,
    }
