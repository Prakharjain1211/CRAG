from typing import Literal


def route_after_grading(state) -> Literal["generate", "web_search"]:
    if state["documents_relevant"]:
        return "generate"
    return "web_search"
