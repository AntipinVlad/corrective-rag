from pathlib import Path

import pytest

from loader import extract_python_content, load_docs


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
