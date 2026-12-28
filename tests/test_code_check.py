import pytest

from code_check import find_unsupported_code

SOURCE = """Pause the graph with `interrupt()`:

```python
from langgraph.types import Command, interrupt

def approve(state):
    ok = interrupt("Approve?")  # waits for a human
    return {"ok": ok}
```

Then call `graph.invoke(Command(resume=True), config)`."""


def block(code: str) -> str:
    return f"Do this:\n\n```python\n{code}\n```\n"


def test_code_copied_from_the_source_is_supported():
    answer = block('ok = interrupt("Approve?")\nreturn {"ok": ok}') + "Resume with `Command(resume=True)`."

    assert find_unsupported_code(answer, [SOURCE]) == []


def test_invented_line_in_a_code_block_is_reported():
    answer = block('from langgraph.checkpointers import MemorySaver\nok = interrupt("Approve?")')

    assert find_unsupported_code(answer, [SOURCE]) == ["from langgraph.checkpointers import MemorySaver"]


def test_invented_inline_code_is_reported():
    assert find_unsupported_code("Call `graph.resume()` to go on.", [SOURCE]) == ["graph.resume()"]


def test_plain_text_is_not_checked():
    assert find_unsupported_code("Resume the graph by passing None.", [SOURCE]) == []


def test_code_may_come_from_any_source():
    assert find_unsupported_code("Use `interrupt()` and `docker push`.", ["Run docker push.", SOURCE]) == []


@pytest.mark.parametrize("code", [
    'ok   =  interrupt("Approve?")',
    '        ok = interrupt("Approve?")',
    '# Ask a human first\nok = interrupt("Approve?")',
    'ok = interrupt("Approve?")  # my own comment',
    'ok = interrupt("Approve?")\n)\n\n}',
])
def test_formatting_comments_and_brackets_are_not_reported(code):
    assert find_unsupported_code(block(code), [SOURCE]) == []


def test_name_with_different_case_is_reported():
    assert find_unsupported_code("Use `Interrupt()`.", [SOURCE]) == ["Interrupt()"]


def test_repeated_code_is_reported_once_in_order_of_appearance():
    answer = "Use `foo()`.\n" + block("bar()\nfoo()") + "Then `bar()`."

    assert find_unsupported_code(answer, [SOURCE]) == ["foo()", "bar()"]
