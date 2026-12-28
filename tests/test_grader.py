import asyncio
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama

from grader import Grade, build_grader

QUESTION = "How do I pause a graph?"
EXCERPT = "Call interrupt() to pause. Resume with {thread_id}."


class FakeOllama(HTTPServer):
    """Local stand-in for the Ollama API: records requests, always replies with `reply`."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), FakeOllamaHandler)
        self.reply = ""
        self.requests: list[dict] = []


class FakeOllamaHandler(BaseHTTPRequestHandler):
    server: FakeOllama

    def do_POST(self) -> None:
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        message = {"role": "assistant", "content": self.server.reply}
        body = json.dumps({"model": "fake", "message": message, "done": True, "done_reason": "stop"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def ollama():
    with FakeOllama() as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        yield server
        server.shutdown()
        thread.join()


def grade(server: FakeOllama) -> Grade:
    llm = ChatOllama(model="fake", base_url=f"http://127.0.0.1:{server.server_port}")
    return asyncio.run(build_grader(llm).ainvoke({"question": QUESTION, "excerpt": EXCERPT}))


@pytest.mark.parametrize("verdict", ["yes", "no"])
def test_reply_is_parsed_into_grade(ollama, verdict):
    ollama.reply = json.dumps({"reason": "Shows interrupt().", "relevant": verdict})

    assert grade(ollama) == Grade(reason="Shows interrupt().", relevant=verdict)


def test_model_receives_question_and_excerpt(ollama):
    ollama.reply = '{"reason": "ok", "relevant": "yes"}'

    grade(ollama)

    human_message = ollama.requests[0]["messages"][-1]["content"]
    assert QUESTION in human_message
    assert EXCERPT in human_message


def test_schema_sent_to_ollama_asks_for_reason_before_verdict(ollama):
    # The model writes fields in schema order, so the verdict can build on the reason.
    ollama.reply = '{"reason": "ok", "relevant": "yes"}'

    grade(ollama)

    schema = ollama.requests[0]["format"]
    assert list(schema["properties"]) == ["reason", "relevant"]
    assert schema["properties"]["relevant"]["enum"] == ["yes", "no"]
    assert schema["required"] == ["reason", "relevant"]


@pytest.mark.parametrize("reply", [
    '{"reason": "Not sure.", "relevant": "maybe"}',
    '{"reason": "No verdict."}',
    "The excerpt is relevant.",
])
def test_invalid_reply_raises_instead_of_guessing(ollama, reply):
    ollama.reply = reply

    with pytest.raises(OutputParserException):
        grade(ollama)
