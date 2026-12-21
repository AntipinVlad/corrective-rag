import re
from pathlib import Path

import yaml
from langchain_core.documents import Document

BASE_URL = "https://docs.langchain.com/oss/python"

JS_BLOCK = re.compile(r"^[ \t]*:::js[ \t]*\n.*?^[ \t]*:::[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE)
MARKER_LINE = re.compile(r"^[ \t]*:::(?:python)?[ \t]*(?:\n|\Z)", re.MULTILINE)


def extract_python_content(text: str) -> str:
    without_js = JS_BLOCK.sub("", text)
    return MARKER_LINE.sub("", without_js)


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    _, frontmatter, body = text.split("---\n", maxsplit=2)
    return yaml.safe_load(frontmatter), body


def load_docs(docs_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(docs_dir.rglob("*.mdx")):
        frontmatter, body = split_frontmatter(path.read_text(encoding="utf-8"))
        content = extract_python_content(body).strip()
        if not content:
            continue

        page = path.relative_to(docs_dir.parent).with_suffix("").as_posix()
        docs.append(Document(
            page_content=content,
            metadata={"title": frontmatter["title"], "source": f"{BASE_URL}/{page}"},
        ))
    return docs
