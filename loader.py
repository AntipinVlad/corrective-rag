import re
from pathlib import Path

import yaml
from langchain_core.documents import Document

BASE_URL = "https://docs.langchain.com/oss/python"

JS_BLOCK = re.compile(r"^[ \t]*:::js[ \t]*\n.*?^[ \t]*:::[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE)
MARKER_LINE = re.compile(r"^[ \t]*:::(?:python)?[ \t]*(?:\n|\Z)", re.MULTILINE)
MDX_TAG = re.compile(r"</?[A-Z][A-Za-z0-9]*(?P<attrs>[^<>]*?)(?:/>[ \t]?|>)")
TITLE_ATTR = re.compile(r'\btitle="(?P<title>[^"]*)"')
TOOLTIP = re.compile(r'<Tooltip\b[^<>]*?\btip="(?P<tip>[^"]*)"[^<>]*>(?P<content>.*?)</Tooltip>')


def extract_python_content(text: str) -> str:
    without_js = JS_BLOCK.sub("", text)
    return MARKER_LINE.sub("", without_js)


def _tag_to_title(tag: re.Match[str]) -> str:
    title = TITLE_ATTR.search(tag["attrs"])
    return title["title"] if title else ""


def strip_mdx_tags(text: str) -> str:
    lines = []
    in_code = False
    for line in text.splitlines(keepends=True):
        is_fence = line.lstrip().startswith("```")
        if is_fence:
            in_code = not in_code
        if is_fence or in_code:
            lines.append(line)
            continue

        with_tooltips = TOOLTIP.sub(r"\g<content> (\g<tip>)", line)
        cleaned = MDX_TAG.sub(_tag_to_title, with_tooltips)
        if cleaned != line and not cleaned.strip():
            continue
        lines.append(cleaned)
    return "".join(lines)


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    _, frontmatter, body = text.split("---\n", maxsplit=2)
    return yaml.safe_load(frontmatter), body


def load_docs(docs_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(docs_dir.rglob("*.mdx")):
        frontmatter, body = split_frontmatter(path.read_text(encoding="utf-8"))
        content = strip_mdx_tags(extract_python_content(body)).strip()
        if not content:
            continue

        page = path.relative_to(docs_dir.parent).with_suffix("").as_posix()
        docs.append(Document(
            page_content=content,
            metadata={"title": frontmatter["title"], "source": f"{BASE_URL}/{page}"},
        ))
    return docs
