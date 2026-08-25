from tavily import TavilyClient

from app.config import settings


client = TavilyClient(api_key=settings.TAVILY_API_KEY)


def web_search(query: str, max_results: int | None = None):
    results = client.search(
        query=query,
        max_results=max_results or settings.WEB_SEARCH_MAX_RESULTS,
    )
    return results.get("results", [])
