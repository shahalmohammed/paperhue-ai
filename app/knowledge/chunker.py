"""
Splits documents into small, self-contained chunks.
Pure functions: no I/O, easy to test.
"""

import re

from app.knowledge.models import Chunk, Document

_FRONTMATTER = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n?", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MDX_IMPORT = re.compile(r"^(import|export) .*$", re.MULTILINE)
_HEADING_SPLIT = re.compile(r"\n(?=#{1,3}\s)")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def clean_markdown(text: str) -> str:
    text = text.lstrip("﻿")
    text = _FRONTMATTER.sub("", text)
    text = _HTML_COMMENT.sub("", text)
    text = _MDX_IMPORT.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_document(document: Document, max_chars: int) -> list[Chunk]:
    """
    Splits by headings (#, ##, ###), then by paragraphs, so a chunk never
    exceeds `max_chars` unless a single paragraph is longer than that.
    """
    texts: list[str] = []
    for section in _HEADING_SPLIT.split(clean_markdown(document.content)):
        buffer = ""
        for paragraph in _PARAGRAPH_SPLIT.split(section):
            candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
            if buffer and len(candidate) > max_chars:
                texts.append(buffer)
                buffer = paragraph
            else:
                buffer = candidate
        texts.append(buffer)

    cleaned = [t.strip() for t in texts if t.strip()]
    return [Chunk(id=f"{document.source}#{i}", source=document.source, text=t) for i, t in enumerate(cleaned)]


def chunk_documents(documents: list[Document], max_chars: int) -> list[Chunk]:
    return [chunk for doc in documents for chunk in chunk_document(doc, max_chars)]
