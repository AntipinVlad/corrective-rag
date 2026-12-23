from langchain_core.documents import Document

from splitter import split_by_headers, split_documents

PAGE_METADATA = {
    "title": "Persistence",
    "source": "https://docs.langchain.com/oss/python/langgraph/persistence",
}


def make_doc(text: str) -> Document:
    return Document(page_content=text, metadata=dict(PAGE_METADATA))


def test_each_h2_starts_new_section_with_header_line_in_text():
    doc = make_doc("## Quickstart\nCompile the graph.\n\n## Checkpoints\nA checkpoint is a snapshot.")

    sections = split_by_headers(doc)

    assert [section.page_content for section in sections] == [
        "## Quickstart\nCompile the graph.",
        "## Checkpoints\nA checkpoint is a snapshot.",
    ]
    assert [section.metadata["h2"] for section in sections] == ["Quickstart", "Checkpoints"]


def test_text_before_first_header_is_section_without_headers():
    doc = make_doc("Persistence keeps state.\n\n## Quickstart\nCompile the graph.")

    first, _ = split_by_headers(doc)

    assert first.page_content == "Persistence keeps state."
    assert first.metadata == PAGE_METADATA


def test_doc_starting_with_header_has_no_empty_first_section():
    doc = make_doc("## Quickstart\nCompile the graph.")

    assert len(split_by_headers(doc)) == 1


def test_h3_section_keeps_parent_h2():
    doc = make_doc("## Checkpoints\nIntro.\n### Replay\nReplay text.")

    _, replay = split_by_headers(doc)

    assert (replay.metadata["h2"], replay.metadata["h3"]) == ("Checkpoints", "Replay")


def test_new_h2_resets_h3():
    doc = make_doc("## Checkpoints\n### Replay\nReplay text.\n## Stores\nStore text.")

    stores = split_by_headers(doc)[-1]

    assert stores.metadata["h2"] == "Stores"
    assert "h3" not in stores.metadata


def test_header_only_section_is_merged_into_next_section():
    doc = make_doc("## Checkpoints\n### Replay\nReplay text.")

    [section] = split_by_headers(doc)

    assert section.page_content == "## Checkpoints\n### Replay\nReplay text."
    assert (section.metadata["h2"], section.metadata["h3"]) == ("Checkpoints", "Replay")


def test_header_without_text_at_end_is_dropped():
    doc = make_doc("## Quickstart\nText.\n\n## Related")

    [section] = split_by_headers(doc)

    assert section.page_content == "## Quickstart\nText."


def test_h4_does_not_start_section():
    doc = make_doc("## Checkpoints\n#### Details\nDetails text.")

    [section] = split_by_headers(doc)

    assert section.page_content == "## Checkpoints\n#### Details\nDetails text."


def test_headers_inside_code_block_do_not_start_section():
    code = "```python\n# comment\n## not a header\nx = 1\n```"
    doc = make_doc(f"## Example\n{code}")

    [section] = split_by_headers(doc)

    assert section.page_content == f"## Example\n{code}"


def test_code_indentation_is_preserved():
    code = "```python\nclass Sections(BaseModel):\n    sections: list[str]\n```"
    doc = make_doc(f"## Schema\n{code}")

    [section] = split_by_headers(doc)

    assert "\n    sections: list[str]\n" in section.page_content


def test_every_section_keeps_page_metadata():
    doc = make_doc("Intro.\n## Quickstart\nText.\n### Setup\nMore text.")

    sections = split_by_headers(doc)

    assert all(section.metadata.items() >= PAGE_METADATA.items() for section in sections)


def test_source_document_metadata_is_not_modified():
    doc = make_doc("## Quickstart\nText.")

    split_by_headers(doc)

    assert doc.metadata == PAGE_METADATA


def test_split_documents_chunks_keep_page_metadata_and_headers():
    doc = make_doc("## Quickstart\n" + "word " * 500)

    chunks = split_documents([doc], chunk_size=1000, chunk_overlap=100)

    assert len(chunks) > 1
    assert all(chunk.metadata == {**PAGE_METADATA, "h2": "Quickstart"} for chunk in chunks)


def test_split_documents_chunks_do_not_exceed_chunk_size():
    doc = make_doc("## Quickstart\n" + "word " * 500)

    chunks = split_documents([doc], chunk_size=1000, chunk_overlap=100)

    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)
