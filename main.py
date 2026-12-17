import os

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama


def build_chain(llm: BaseChatModel) -> Runnable[dict[str, str], str]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You explain technical terms to a {level} developer. The answer must be no longer than 3 sentences."),
        ("human", "What is {term}?"),
    ])
    return prompt | llm | StrOutputParser()


def model_call(term: str, level: str) -> None:
    llm = ChatOllama(
        model=os.environ['CHAT_MODEL'],
        temperature=0,
        reasoning="low"
    )
    chain = build_chain(llm)

    for chunk in chain.stream({"term": term, "level": level}):
        print(chunk, end="", flush=True)


if __name__ == '__main__':
    load_dotenv()
    model_call("LangChain", "junior")
