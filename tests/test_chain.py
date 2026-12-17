import pytest
from langchain_core.language_models import FakeListChatModel

from main import build_chain


@pytest.fixture
def chain():
    fake_llm = FakeListChatModel(responses=["fake answer"])
    return build_chain(fake_llm)


def test_chain_returns_model_answer_as_string(chain):
    result = chain.invoke({"term": "LangChain", "level": "junior"})

    assert result == "fake answer"


def test_chain_fails_when_level_is_missing(chain):
    with pytest.raises(KeyError, match="level"):
        chain.invoke({"term": "LangChain"})

def test_chain_fails_when_terms_are_missing(chain):
    with pytest.raises(KeyError, match="term"):
        chain.invoke({"level": "low"})