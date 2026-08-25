from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import settings


class DocumentGrade(BaseModel):
    relevant: Literal["yes", "no"]


llm = ChatOpenAI(
    model=settings.LLM_MODEL,
    temperature=settings.LLM_TEMPERATURE,
)

grader_llm = llm.with_structured_output(DocumentGrade)
