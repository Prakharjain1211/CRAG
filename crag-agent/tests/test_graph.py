from app.graph.router import route_after_grading


def test_route_to_generate_when_relevant():
    state = {"documents_relevant": True}
    assert route_after_grading(state) == "generate"


def test_route_to_web_search_when_not_relevant():
    state = {"documents_relevant": False}
    assert route_after_grading(state) == "web_search"
