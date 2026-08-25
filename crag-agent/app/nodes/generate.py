from app.llm.models import llm
from app.llm.prompts import GENERATION_PROMPT
from app.utils.logger import get_logger

logger = get_logger(__name__)


def generate_answer(state):
    question = state["question"]
    documents = state.get("documents") or []
    web_documents = state.get("web_documents") or []

    all_documents = documents + web_documents
    context = "\n\n".join(doc.page_content for doc in all_documents)

    prompt = GENERATION_PROMPT.format(question=question, context=context)
    response = llm.invoke(prompt)

    logger.info("Generated answer (%d chars)", len(response.content))
    return {"answer": response.content}
