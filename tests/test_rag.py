import asyncio

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import Field

from grader import Grade
from rag import NO_ANSWER, build_grader_llm, build_llm, build_rag_chain, format_query, unique_sources

INTERRUPTS_URL = "https://docs.langchain.com/oss/python/langgraph/interrupts"
STREAMING_URL = "https://docs.langchain.com/oss/python/langgraph/streaming"
QUESTION = "How do I pause a graph?"


class RecordingRetriever(BaseRetriever):
    docs: list[Document]
    queries: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        self.queries.append(query)
        return self.docs


class RecordingChatModel(FakeListChatModel):
    prompts: list[list[BaseMessage]] = Field(default_factory=list)

    def _call(self, messages, *args, **kwargs) -> str:
        self.prompts.append(messages)
        return super()._call(messages, *args, **kwargs)


def make_doc(text: str, source: str = INTERRUPTS_URL) -> Document:
    return Document(page_content=text, metadata={"source": source})


@pytest.fixture
def retriever():
    return RecordingRetriever(docs=[
        make_doc("Call interrupt() to pause."),
        make_doc('Resume with Command(resume={"ok": True}).'),
        make_doc("Stream tokens with messages mode.", STREAMING_URL),
    ])


def grader_rejecting(*rejected: str) -> Runnable[dict[str, str], Grade]:
    """Grader that says "no" to the listed excerpts and "yes" to all others."""
    def grade(data: dict[str, str]) -> Grade:
        return Grade(reason="test", relevant="no" if data["excerpt"] in rejected else "yes")

    return RunnableLambda(grade)


ACCEPT_ALL = grader_rejecting()


def ask(retriever: BaseRetriever, llm: FakeListChatModel, grader: Runnable[dict[str, str], Grade] = ACCEPT_ALL) -> dict:
    return asyncio.run(build_rag_chain(retriever, llm, grader).ainvoke(QUESTION))


def test_format_query_adds_qwen3_instruction():
    query = format_query(QUESTION)

    assert query.startswith("Instruct: ")
    assert query.endswith(f"\nQuery:{QUESTION}")


def test_unique_sources_removes_duplicates_and_keeps_order():
    docs = [make_doc("a", STREAMING_URL), make_doc("b", INTERRUPTS_URL), make_doc("c", STREAMING_URL)]

    assert unique_sources(docs) == [STREAMING_URL, INTERRUPTS_URL]


def test_retriever_receives_question_with_instruction(retriever):
    ask(retriever, FakeListChatModel(responses=["Use interrupt()."]))

    assert retriever.queries == [format_query(QUESTION)]


def test_model_receives_all_relevant_chunks_and_original_question(retriever):
    llm = RecordingChatModel(responses=["Use interrupt()."])

    ask(retriever, llm)

    human_message = llm.prompts[0][-1].content
    for doc in retriever.docs:
        assert doc.page_content in human_message
    assert QUESTION in human_message
    assert "Instruct:" not in human_message


def test_system_prompt_tells_model_the_exact_refusal_phrase(retriever):
    llm = RecordingChatModel(responses=["Use interrupt()."])

    ask(retriever, llm)

    assert NO_ANSWER in llm.prompts[0][0].content


def test_answer_is_returned_with_sources(retriever):
    result = ask(retriever, FakeListChatModel(responses=["Use interrupt()."]))

    assert result["answer"] == "Use interrupt()."
    assert result["sources"] == [INTERRUPTS_URL, STREAMING_URL]


@pytest.mark.parametrize("refusal", [NO_ANSWER, f"\n{NO_ANSWER} "])
def test_refusal_has_no_sources(retriever, refusal):
    result = ask(retriever, FakeListChatModel(responses=[refusal]))

    assert result["sources"] == []


def test_answer_is_streamed_in_parts_before_sources(retriever):
    chain = build_rag_chain(retriever, FakeListChatModel(responses=["Use interrupt()."]), ACCEPT_ALL)

    async def collect() -> list[dict]:
        return [chunk async for chunk in chain.astream(QUESTION)]

    chunks = asyncio.run(collect())

    answer_parts = [chunk["answer"] for chunk in chunks if "answer" in chunk]
    assert len(answer_parts) > 1
    assert "".join(answer_parts) == "Use interrupt()."
    assert chunks[-1] == {"sources": [INTERRUPTS_URL, STREAMING_URL]}


def test_grader_receives_original_question_with_each_chunk(retriever):
    graded: list[dict[str, str]] = []

    def grade(data: dict[str, str]) -> Grade:
        graded.append(data)
        return Grade(reason="test", relevant="yes")

    ask(retriever, FakeListChatModel(responses=["Use interrupt()."]), RunnableLambda(grade))

    assert sorted(data["excerpt"] for data in graded) == sorted(doc.page_content for doc in retriever.docs)
    assert {data["question"] for data in graded} == {QUESTION}


def test_rejected_chunk_reaches_neither_model_nor_sources(retriever):
    llm = RecordingChatModel(responses=["Use interrupt()."])
    rejected = retriever.docs[2].page_content

    result = ask(retriever, llm, grader_rejecting(rejected))

    human_message = llm.prompts[0][-1].content
    assert rejected not in human_message
    assert retriever.docs[0].page_content in human_message
    assert result["sources"] == [INTERRUPTS_URL]


def test_result_keeps_all_chunks_with_their_grades(retriever):
    result = ask(retriever, FakeListChatModel(responses=["Use interrupt()."]),
                 grader_rejecting(retriever.docs[1].page_content))

    assert result["docs"] == retriever.docs
    assert [grade.relevant for grade in result["grades"]] == ["yes", "no", "yes"]
    assert result["relevant_docs"] == [retriever.docs[0], retriever.docs[2]]


def test_no_relevant_chunks_gives_refusal_without_calling_model(retriever):
    llm = RecordingChatModel(responses=["Invented answer."])

    result = ask(retriever, llm, grader_rejecting(*(doc.page_content for doc in retriever.docs)))

    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []
    assert llm.prompts == []


def test_grader_failure_stops_the_chain(retriever):
    llm = RecordingChatModel(responses=["Use interrupt()."])

    def fail_on_one(data: dict[str, str]) -> Grade:
        if data["excerpt"] == retriever.docs[1].page_content:
            raise ValueError("broken grade")
        return Grade(reason="test", relevant="yes")

    with pytest.raises(ValueError, match="broken grade"):
        ask(retriever, llm, RunnableLambda(fail_on_one))
    assert llm.prompts == []


def test_llm_has_explicit_context_window():
    # Ollama's default here is 4096 tokens for the prompt and the answer together.
    assert build_llm("any-model").num_ctx == 8192
    assert build_grader_llm("any-model").num_ctx == 8192


def test_grader_llm_does_not_request_thinking():
    # Small models such as llama3.2 have no thinking mode.
    assert build_grader_llm("any-model").reasoning is None
