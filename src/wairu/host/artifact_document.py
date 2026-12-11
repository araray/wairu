"""Project retained Markdown into the browser's limited set of document elements."""

from markdown_it import MarkdownIt

MARKDOWN_TYPE = "text/markdown"
MARKDOWN_PREVIEW_BYTES = 128 * 1024
_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")
_TAGS = frozenset((
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "ul", "ol", "li",
    "table", "thead", "tbody", "tr", "th", "td", "strong", "em", "a",
))


def markdown_document(data: bytes):
    """Send element instructions so the client can build a document without parsing HTML."""
    def elements(tokens):
        for token in tokens:
            if token.type == "inline":
                yield from elements(token.children or ())
            elif token.type in ("text", "html_inline", "html_block", "image"):
                yield {"text": token.content}
            elif token.type in ("fence", "code_block", "code_inline"):
                yield {"tag": "code" if token.type == "code_inline" else "pre", "text": token.content}
            elif token.type in ("hardbreak", "hr"):
                yield {"tag": "br" if token.type == "hardbreak" else "hr"}
            elif token.type == "softbreak":
                yield {"text": " "}
            elif token.tag in _TAGS:
                item = {"tag": token.tag, "nesting": token.nesting}
                if token.type == "link_open":
                    href = token.attrGet("href")
                    if isinstance(href, str) and href.startswith(("https://", "http://")):
                        item["href"] = href
                if token.type == "ordered_list_open" and type(start := token.attrGet("start")) is int:
                    item["start"] = start
                yield item

    source = data.decode("utf-8", errors="replace")
    return list(elements(_MARKDOWN.parse(source)))
