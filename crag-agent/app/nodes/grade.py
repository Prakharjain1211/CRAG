from app.llm.models import grader_llm
from app.llm.prompts import GRADING_PROMPT
from app.utils.logger import get_logger

logger = get_logger(__name__)


def grade_documents(state):
    question = state["question"]
    documents = state["documents"]

    relevant_documents = []
    for document in documents:
        prompt = GRADING_PROMPT.format(
            question=question,
            document=document.page_content,
        )
        result = grader_llm.invoke(prompt)
        if result.relevant == "yes":
            relevant_documents.append(document)

    logger.info(
        "Graded %d/%d documents as relevant",
        len(relevant_documents),
        len(documents),
    )
    return {
        "documents": relevant_documents,
        "documents_relevant": len(relevant_documents) > 0,
    }
