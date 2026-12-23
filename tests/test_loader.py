from pathlib import Path

import pytest

from loader import extract_python_content, load_docs, strip_mdx_tags


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "langgraph"
    directory.mkdir()
    return directory


def write_page(docs_dir: Path, relative_path: str, title: str, body: str) -> None:
    path = docs_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ntitle: {title}\n---\n{body}", encoding="utf-8")


def test_extract_removes_js_block_and_keeps_python_and_shared_text():
    text = "Intro\n:::python\npython code\n:::\n:::js\njs code\n:::\nOutro\n"

    assert extract_python_content(text) == "Intro\npython code\nOutro\n"


def test_extract_removes_indented_markers_and_keeps_code_indentation():
    text = "- step\n  :::python\n  ```python\n  x = 1\n  ```\n  :::\n  :::js\n  const x = 1;\n  :::\n"

    assert extract_python_content(text) == "- step\n  ```python\n  x = 1\n  ```\n"


def test_extract_keeps_colons_inside_a_line():
    text = ":::python\n```mermaid\n\t__start__([<p>__start__</p>]):::first\n```\n:::\n"

    assert extract_python_content(text) == "```mermaid\n\t__start__([<p>__start__</p>]):::first\n```\n"


def test_extract_keeps_line_that_ends_with_colons():
    text = ":::python\nSeparator :::\n:::\n"

    assert extract_python_content(text) == "Separator :::\n"


def test_extract_removes_marker_at_end_of_text_without_newline():
    text = "Intro\n:::js\njs code\n:::"

    assert extract_python_content(text) == "Intro\n"


def test_strip_mdx_removes_opening_and_closing_tag_lines():
    text = "Intro\n<Note>\nText\n</Note>\n"

    assert strip_mdx_tags(text) == "Intro\nText\n"


def test_strip_mdx_keeps_blank_lines_between_paragraphs():
    text = "First paragraph.\n\n<Note>\nSecond paragraph.\n</Note>\n"

    assert strip_mdx_tags(text) == "First paragraph.\n\nSecond paragraph.\n"


def test_strip_mdx_replaces_tag_with_its_title():
    text = '<Accordion title="Example: using Redis store">\nBody\n</Accordion>\n'

    assert strip_mdx_tags(text) == "Example: using Redis store\nBody\n"


def test_strip_mdx_keeps_title_and_drops_other_attributes():
    text = '<Card title="Persistence" icon="database" href="/oss/langgraph/persistence">\n'

    assert strip_mdx_tags(text) == "Persistence\n"


def test_strip_mdx_keeps_tooltip_text_after_its_content():
    text = '| State inspection | <Tooltip tip="Available for the current invocation only.">⚠️</Tooltip> | ✅ |\n'

    assert strip_mdx_tags(text) == "| State inspection | ⚠️ (Available for the current invocation only.) | ✅ |\n"


def test_strip_mdx_removes_self_closing_tag_line():
    text = "Intro\n<AgenticRagSetupEnvPy />\nOutro\n"

    assert strip_mdx_tags(text) == "Intro\nOutro\n"


def test_strip_mdx_removes_tag_inside_text_line():
    text = '- <Icon icon="link" /> [Handling interrupts](#interrupts): Pair IDs\n'

    assert strip_mdx_tags(text) == "- [Handling interrupts](#interrupts): Pair IDs\n"


def test_strip_mdx_handles_indented_tags():
    text = '  <Tab title="Async">\n  Text\n  </Tab>\n'

    assert strip_mdx_tags(text) == "  Async\n  Text\n"


def test_strip_mdx_keeps_tags_inside_code_block():
    text = "```tsx\n<Tab>\n  <Note />\n</Tab>\n```\n"

    assert strip_mdx_tags(text) == text


def test_strip_mdx_keeps_lowercase_html_tags():
    text = '<div>\n<a id="checkpoints" />\n</div>\n'

    assert strip_mdx_tags(text) == text


def test_load_docs_builds_title_and_source_for_nested_page(docs_dir):
    write_page(docs_dir, "errors/MISSING_CHECKPOINTER.mdx", "MISSING_CHECKPOINTER", "Error text\n")

    [doc] = load_docs(docs_dir)

    assert doc.metadata == {
        "title": "MISSING_CHECKPOINTER",
        "source": "https://docs.langchain.com/oss/python/langgraph/errors/MISSING_CHECKPOINTER",
    }


def test_load_docs_content_excludes_frontmatter_and_js(docs_dir):
    write_page(docs_dir, "persistence.mdx", "Persistence", "Intro\n:::js\njs code\n:::\n")

    [doc] = load_docs(docs_dir)

    assert doc.page_content == "Intro"


def test_load_docs_skips_page_with_only_frontmatter(docs_dir):
    write_page(docs_dir, "changelog-py.mdx", "Changelog", "")

    assert load_docs(docs_dir) == []


def test_load_docs_skips_page_with_only_js_content(docs_dir):
    write_page(docs_dir, "js-only.mdx", "JS only", ":::js\njs code\n:::\n")

    assert load_docs(docs_dir) == []


def test_load_docs_reads_file_with_windows_line_endings(docs_dir):
    (docs_dir / "overview.mdx").write_bytes(b"---\r\ntitle: Overview\r\n---\r\nText\r\n")

    [doc] = load_docs(docs_dir)

    assert (doc.metadata["title"], doc.page_content) == ("Overview", "Text")


def test_load_docs_content_excludes_mdx_tags(docs_dir):
    write_page(docs_dir, "interrupts.mdx", "Interrupts", "Intro\n<Tip>\nUse a checkpointer.\n</Tip>\n")

    [doc] = load_docs(docs_dir)

    assert doc.page_content == "Intro\nUse a checkpointer."
