from langchain_core.documents import Document

from app.nodes.grade import grade_documents


class FakeGrade:
    def __init__(self, relevant: str):
        self.relevant = relevant


def _run_grading(monkeypatch, grades):
    call_count = {"count": 0}

    def fake_invoke(prompt):
        result = FakeGrade(grades[call_count["count"]])
        call_count["count"] += 1
        return result

    monkeypatch.setattr("app.nodes.grade.grader_llm", type("G", (), {"invoke": staticmethod(fake_invoke)}))

    state = {
        "question": "What is Kubernetes?",
        "documents": [
            Document(page_content="Kubernetes is a container orchestrator."),
            Document(page_content="Chocolate cake recipe."),
        ],
    }
    return grade_documents(state)


def test_grade_documents_filters_and_sets_flag(monkeypatch):
    result = _run_grading(monkeypatch, ["yes", "no"])
    assert len(result["documents"]) == 1
    assert result["documents_relevant"] is True


def test_grade_documents_all_irrelevant(monkeypatch):
    result = _run_grading(monkeypatch, ["no", "no"])
    assert len(result["documents"]) == 0
    assert result["documents_relevant"] is False
