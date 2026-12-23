import random
import re
import statistics
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loader import load_docs

DOCS_DIR = Path("data/docs/src/oss/langgraph")
TINY_CHUNK = 200
EMBEDDING_CHARS_PER_SECOND = 98 * 4  # ~98 токенов/с, ~4 символа на токен

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

HEADER_LINE = re.compile(r"^(?P<marks>#{2,3}) (?P<text>.+?)\s*$")
HEADER_KEYS = ("h2", "h3")

def _make_section(lines: list[str], page_metadata: dict[str, str], headers: dict[str, str]) -> Document:
    return Document(page_content="\n".join(lines).strip(), metadata={**page_metadata, **headers})

def split_by_headers(doc: Document) -> list[Document]:
    sections = []
    headers: dict[str, str] = {}
    lines: list[str] = []
    has_body = False
    in_code = False

    for line in doc.page_content.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        header = None if in_code else HEADER_LINE.match(line)

        if header and has_body:
            sections.append(_make_section(lines, doc.metadata, headers))
            lines, has_body = [], False

        if header and header["marks"] == "##":
            headers = {"h2": header["text"]}
        elif header:
            headers = {**headers, "h3": header["text"]}
        elif line.strip():
            has_body = True
        lines.append(line)

    if has_body:
        sections.append(_make_section(lines, doc.metadata, headers))
    return sections

def split_documents(docs: list[Document], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[Document]:
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    sections = [section for doc in docs for section in split_by_headers(doc)]
    return recursive_splitter.split_documents(sections)

def has_broken_code_block(text: str) -> bool:
    fences = sum(line.lstrip().startswith("```") for line in text.splitlines())
    return fences % 2 == 1

def has_mdx_tag_line(text: str) -> bool:
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code and re.match(r"\s*</?[A-Z]", line):
            return True
    return False

def print_report(chunks: list[Document], chunk_size: int) -> None:
    sizes = sorted(len(chunk.page_content) for chunk in chunks)
    deciles = statistics.quantiles(sizes, n=10)
    header_keys = set(HEADER_KEYS)

    print(f"chunk_size={chunk_size}: {len(chunks)} chunks")
    print(f"  size: p10={deciles[0]:.0f} median={statistics.median(sizes):.0f} p90={deciles[-1]:.0f} max={sizes[-1]}")
    print(f"  tiny (<{TINY_CHUNK}): {sum(size < TINY_CHUNK for size in sizes)}")
    print(f"  over chunk_size: {sum(size > chunk_size for size in sizes)}")
    print(f"  broken code blocks: {sum(has_broken_code_block(chunk.page_content) for chunk in chunks)}")
    print(f"  chunks with MDX tags: {sum(has_mdx_tag_line(chunk.page_content) for chunk in chunks)}")
    print(f"  without section header: {sum(not header_keys & chunk.metadata.keys() for chunk in chunks)}")
    print(f"  embedding time: ~{sum(sizes) / EMBEDDING_CHARS_PER_SECOND / 60:.0f} min")

def print_chunk(chunk: Document) -> None:
    print("=" * 80)
    print(chunk.metadata)
    print("-" * 80)
    print(chunk.page_content)


if __name__ == '__main__':
    docs = load_docs(DOCS_DIR)

    for size in (800, 1500, 2500):
        print_report(split_documents(docs, chunk_size=size), size)

    chunks = split_documents(docs)
    for chunk in random.Random(42).sample(chunks, 3):
        print_chunk(chunk)
    print_chunk(min(chunks, key=lambda chunk: len(chunk.page_content)))