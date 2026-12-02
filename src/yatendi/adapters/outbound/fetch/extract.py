"""Plain text out of what people upload: Markdown, text, HTML and PDF."""

from __future__ import annotations

import io
from html.parser import HTMLParser

_SKIPPED = {"script", "style", "noscript", "template", "svg", "nav", "footer", "form"}
_BLOCKS = {"p", "div", "li", "tr", "br", "section", "article", "table", "ul", "ol"}
_HEADINGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####"}


class FileTextExtractor:
    def extract(self, data: bytes, *, media_type: str | None, filename: str | None) -> str:
        kind = _kind(media_type, filename)
        if kind == "pdf":
            from pypdf import PdfReader  # imported late: only PDFs need it

            reader = PdfReader(io.BytesIO(data))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        if kind == "html":
            return html_to_text(data.decode("utf-8", errors="replace"))
        if kind == "text":
            return data.decode("utf-8", errors="replace")
        raise ValueError(f"unsupported file type: {media_type or filename or 'unknown'}")


def _kind(media_type: str | None, filename: str | None) -> str | None:
    extension = (filename or "").rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    media_type = (media_type or "").lower()
    if media_type == "application/pdf" or extension == "pdf":
        return "pdf"
    if "html" in media_type or extension in ("html", "htm"):
        return "html"
    if media_type.startswith("text/") or extension in ("md", "markdown", "txt"):
        return "text"
    return None


class _TextOnly(HTMLParser):
    """Keeps visible text and headings; drops scripts, styles and page chrome."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED:
            self._skipping += 1
        elif tag in _HEADINGS:
            # Headings become Markdown headings, so chunking keeps the page's structure.
            self.parts.append(f"\n\n{_HEADINGS[tag]} ")
        elif tag in _BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED:
            self._skipping = max(0, self._skipping - 1)
        elif tag in _HEADINGS or tag in _BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextOnly()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()
