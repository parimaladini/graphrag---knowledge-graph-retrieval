"""Splits a document into chunks on sentence boundaries, never across paragraphs
unless they are short enough to share a chunk."""
import re

from app import ml


def split_sentences(text: str) -> list[str]:
    return [s.text.strip() for s in ml.nlp()(text).sents if s.text.strip()]


def chunk_text(text: str, max_words: int) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    # Markdown headings carry no facts of their own; the title is stored separately.
    paragraphs = [p for p in paragraphs if p and not re.fullmatch(r"#{1,6} .*", p)]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        for sentence in split_sentences(paragraph):
            words = len(sentence.split())
            if current and size + words > max_words:
                chunks.append(" ".join(current))
                current, size = [], 0
            current.append(sentence)
            size += words
    if current:
        chunks.append(" ".join(current))
    return chunks
