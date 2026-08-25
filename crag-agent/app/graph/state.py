from typing import TypedDict

from langchain_core.documents import Document


class CRAGState(TypedDict):
    question: str
    documents: list[Document]
    web_documents: list[Document]
    documents_relevant: bool
    web_search_required: bool
    answer: str
