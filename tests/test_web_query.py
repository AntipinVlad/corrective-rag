import asyncio

import pytest
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda

from web_query import build_rewriter, mentions_langgraph

QUESTION = "How do I deploy a LangGraph app to AWS Lambda?"


@pytest.mark.parametrize("question", [
    QUESTION,
    "how to deploy langgraph on aws?",
    "Does Lang Graph work with FastAPI?",
    "How do I use Tavily in LangChain?",
    "Как запустить LangGraph в AWS Lambda?",
])
def test_question_naming_the_library_may_go_to_the_web(question):
    assert mentions_langgraph(question)


@pytest.mark.parametrize("question", [
    "How do I deploy to AWS Lambda?",
    "What is the capital of France?",
    "How do I draw a graph?",
    "What does the slang graph show?",
    "",
])
def test_question_not_naming_the_library_stays_offline(question):
    assert not mentions_langgraph(question)


def rewrite(reply: str, prompts: list[PromptValue] | None = None) -> str:
    """Run the rewriter with a model that always answers `reply`."""
    def fake_model(prompt: PromptValue) -> AIMessage:
        if prompts is not None:
            prompts.append(prompt)
        return AIMessage(reply)

    return asyncio.run(build_rewriter(RunnableLambda(fake_model)).ainvoke({"question": QUESTION}))


def test_rewriter_sends_the_question_to_the_model():
    prompts: list[PromptValue] = []

    rewrite("langgraph aws lambda deployment", prompts)

    assert QUESTION in prompts[0].to_messages()[-1].content


def test_rewriter_returns_the_query_without_surrounding_whitespace():
    assert rewrite("\n langgraph aws lambda deployment \n") == "langgraph aws lambda deployment"


@pytest.mark.parametrize("reply", ["", " \n"])
def test_empty_query_raises_instead_of_searching_for_nothing(reply):
    with pytest.raises(ValueError, match="empty search query"):
        rewrite(reply)
