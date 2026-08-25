from unittest.mock import MagicMock, patch

from app.nodes.web_search import search_web


def test_search_web_converts_results_to_documents():
    fake_client = MagicMock()
    fake_client.search.return_value = {
        "results": [
            {
                "url": "https://example.com/1",
                "title": "Result 1",
                "content": "Some content about Kubernetes",
            }
        ]
    }

    with patch("app.nodes.web_search.web_search", lambda q: fake_client.search(q)["results"]):
        state = {"question": "What is Kubernetes?"}
        result = search_web(state)

    assert len(result["web_documents"]) == 1
    document = result["web_documents"][0]
    assert document.metadata["source"] == "https://example.com/1"
    assert "Kubernetes" in document.page_content
