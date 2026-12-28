from typing import Any

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda


def _to_tool_input(query: str) -> dict[str, str]:
    return {"query": query}


def _to_documents(response: dict[str, Any] | str) -> list[Document]:
    # TavilySearch does not raise: an empty search comes back as a string, a failure as {"error": exception}.
    if isinstance(response, str):
        return []
    if "error" in response:
        raise RuntimeError("Web search failed") from response["error"]
    return [
        Document(page_content=result["content"], metadata={"source": result["url"]})
        for result in response["results"]
    ]


def build_web_search(tool: Runnable[dict[str, str], dict[str, Any] | str]) -> Runnable[str, list[Document]]:
    return RunnableLambda(_to_tool_input) | tool | _to_documents
