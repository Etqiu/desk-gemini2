"""
Smart document chunker — splits text into semantically meaningful chunks.

Uses paragraph-aware splitting rather than arbitrary token windows.
Falls back to character-based splitting for very long paragraphs.
"""

from dataclasses import dataclass
from desk.config import settings


@dataclass
class Chunk:
    """A chunk of text with metadata."""
    text: str
    chunk_index: int
    start_char: int
    end_char: int

    @property
    def char_count(self) -> int:
        return len(self.text)


def chunk_text(
    text: str,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Chunk]:
    """
    Split text into overlapping chunks using paragraph-aware splitting.

    Strategy:
    1. Split by double newlines (paragraphs)
    2. Accumulate paragraphs into chunks up to chunk_size
    3. For paragraphs longer than chunk_size, fall back to sentence/character splitting
    4. Apply overlap between consecutive chunks
    """
    if not text or not text.strip():
        return []

    paragraphs = _split_paragraphs(text)
    chunks: list[Chunk] = []
    current_text = ""
    current_start = 0
    position = 0

    for para in paragraphs:
        para_with_sep = para + "\n\n"

        # If single paragraph exceeds chunk_size, split it further
        if len(para) > chunk_size:
            # Flush current buffer first
            if current_text.strip():
                chunks.append(Chunk(
                    text=current_text.strip(),
                    chunk_index=len(chunks),
                    start_char=current_start,
                    end_char=position,
                ))
                # Apply overlap
                overlap_text = current_text[-chunk_overlap:] if len(current_text) > chunk_overlap else current_text
                current_text = overlap_text
                current_start = position - len(overlap_text)

            # Split long paragraph by sentences
            sub_chunks = _split_long_text(para, chunk_size, chunk_overlap)
            for sc in sub_chunks:
                chunks.append(Chunk(
                    text=sc,
                    chunk_index=len(chunks),
                    start_char=position,
                    end_char=position + len(sc),
                ))
            position += len(para_with_sep)
            current_text = ""
            current_start = position
            continue

        # Would adding this paragraph exceed chunk_size?
        if len(current_text) + len(para_with_sep) > chunk_size and current_text.strip():
            chunks.append(Chunk(
                text=current_text.strip(),
                chunk_index=len(chunks),
                start_char=current_start,
                end_char=position,
            ))
            # Apply overlap
            overlap_text = current_text[-chunk_overlap:] if len(current_text) > chunk_overlap else current_text
            current_text = overlap_text + para_with_sep
            current_start = position - len(overlap_text)
        else:
            if not current_text:
                current_start = position
            current_text += para_with_sep

        position += len(para_with_sep)

    # Flush remaining
    if current_text.strip():
        chunks.append(Chunk(
            text=current_text.strip(),
            chunk_index=len(chunks),
            start_char=current_start,
            end_char=position,
        ))

    return chunks


def _split_paragraphs(text: str) -> list[str]:
    """Split text by double newlines, preserving non-empty paragraphs."""
    raw = text.split("\n\n")
    return [p.strip() for p in raw if p.strip()]


def _split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long block of text by sentences, then by characters as fallback."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 > chunk_size and current:
            chunks.append(current.strip())
            # Overlap: keep tail of current
            current = current[-overlap:] + " " + sentence if len(current) > overlap else sentence
        else:
            current = current + " " + sentence if current else sentence

    if current.strip():
        chunks.append(current.strip())

    # If any chunk is still too long (no sentence breaks), force-split
    final = []
    for chunk in chunks:
        if len(chunk) > chunk_size * 1.5:
            for i in range(0, len(chunk), chunk_size - overlap):
                final.append(chunk[i:i + chunk_size])
        else:
            final.append(chunk)

    return final
