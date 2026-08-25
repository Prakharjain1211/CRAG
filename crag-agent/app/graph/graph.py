from langgraph.graph import END, START, StateGraph

from app.graph.router import route_after_grading
from app.graph.state import CRAGState
from app.nodes.generate import generate_answer
from app.nodes.grade import grade_documents
from app.nodes.retrieve import retrieve_documents
from app.nodes.transform import grade_web_documents
from app.nodes.web_search import search_web

workflow = StateGraph(CRAGState)

workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", search_web)
workflow.add_node("grade_web_documents", grade_web_documents)
workflow.add_node("generate", generate_answer)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    route_after_grading,
    {
        "generate": "generate",
        "web_search": "web_search",
    },
)
workflow.add_edge("web_search", "grade_web_documents")
workflow.add_edge("grade_web_documents", "generate")
workflow.add_edge("generate", END)

graph = workflow.compile()
