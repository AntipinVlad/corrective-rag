import re

CODE = re.compile(r"```[^\n]*\n(?P<block>.*?)(?:```|\Z)|`(?P<inline>[^`\n]+)`", re.DOTALL)
COMMENT = re.compile(r"(^|\s)#.*")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _code_pieces(answer: str) -> list[str]:
    """Inline code and lines of code blocks, in order of appearance, without comments."""
    pieces: list[str] = []
    for match in CODE.finditer(answer):
        if match["inline"] is not None:
            pieces.append(match["inline"])
        else:
            pieces.extend(COMMENT.sub("", line) for line in match["block"].splitlines())
    return [_normalize(piece) for piece in pieces if re.search(r"\w", piece)]


def find_unsupported_code(answer: str, sources: list[str]) -> list[str]:
    """Code from the answer that does not appear word for word in any source. Prose is not checked."""
    known = [_normalize(source) for source in sources]
    pieces = dict.fromkeys(_code_pieces(answer))
    return [piece for piece in pieces if not any(piece in source for source in known)]
