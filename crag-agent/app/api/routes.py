from fastapi import APIRouter

from app.api.schemas import QuestionRequest, QuestionResponse
from app.graph.graph import graph
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    result = graph.invoke(
        {
            "question": request.question,
            "documents": [],
            "web_documents": [],
            "documents_relevant": False,
            "web_search_required": False,
            "answer": "",
        }
    )
    return QuestionResponse(answer=result["answer"])
