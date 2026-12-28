import asyncio
from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from web_search import build_web_search

QUERY = "LangGraph deploy AWS Lambda"
BLOG_URL = "https://example.com/langgraph-lambda"
GUIDE_URL = "https://example.org/guide"


def make_result(url: str, content: str) -> dict[str, Any]:
    """One search result with the same fields as a real Tavily response."""
    return {"id": "1", "url": url, "title": "Deploy", "content": content, "score": 0.8, "raw_content": None}


def search(response: dict[str, Any] | str, calls: list[dict[str, str]] | None = None) -> list[Document]:
    """Run the web search with a tool that always returns `response`."""
    def fake_tool(data: dict[str, str]) -> dict[str, Any] | str:
        if calls is not None:
            calls.append(data)
        return response

    return asyncio.run(build_web_search(RunnableLambda(fake_tool)).ainvoke(QUERY))


def test_tool_receives_the_query():
    calls: list[dict[str, str]] = []

    search({"results": [make_result(BLOG_URL, "Use a container image.")]}, calls)

    assert calls == [{"query": QUERY}]


def test_results_become_documents_in_the_same_order():
    docs = search({"results": [
        make_result(BLOG_URL, "Use a container image."),
        make_result(GUIDE_URL, "Set memory to 1024 MB."),
    ]})

    assert [doc.page_content for doc in docs] == ["Use a container image.", "Set memory to 1024 MB."]
    assert [doc.metadata["source"] for doc in docs] == [BLOG_URL, GUIDE_URL]


def test_nothing_found_gives_no_documents():
    # Tavily reports an empty search as a plain string, not as an empty list.
    assert search(f"No search results found for '{QUERY}'. Suggestions: ...") == []


def test_api_failure_raises_instead_of_looking_like_an_empty_search():
    # Tavily returns the exception inside a dict instead of raising it.
    with pytest.raises(RuntimeError, match="Web search failed") as error:
        search({"error": Exception("Error 401: Unauthorized")})
    assert "401" in str(error.value.__cause__)
