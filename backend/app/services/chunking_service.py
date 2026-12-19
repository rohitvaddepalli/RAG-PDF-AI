"""Service for splitting extracted page text into structured overlapping chunks."""

from typing import Any, Dict, List
import re

DEFAULT_CHUNK_SIZE: int = 650
DEFAULT_CHUNK_OVERLAP: int = 100

# Prefer paragraph and sentence boundaries before falling back to spaces.
_SPLIT_DELIMITERS = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")
# Ignore delimiters in the first 40% of a window to avoid tiny trailing chunks.
_MIN_SPLIT_RATIO = 0.4


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Reject invalid chunking configurations before splitting text."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size")


def _find_natural_split_index(
    window: str, chunk_size: int, chunk_overlap: int = 0
) -> int:
    """Return an advancing split offset inside `window`, or -1."""
    min_split_offset = max(int(chunk_size * _MIN_SPLIT_RATIO), chunk_overlap)
    for delimiter in _SPLIT_DELIMITERS:
        delimiter_index = window.rfind(delimiter)
        if delimiter_index == -1:
            continue
        split_offset = delimiter_index + len(delimiter)
        if split_offset > min_split_offset:
            return split_offset
    return -1


def split_text_recursive(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping chunks of roughly `chunk_size` characters.

    Prefers natural paragraph, sentence, and whitespace boundaries before
    falling back to a hard character cut.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    if not text or not text.strip():
        return []

    cleaned_text = re.sub(r"[ \t]+", " ", text.strip())
    if len(cleaned_text) <= chunk_size:
        return [cleaned_text]

    chunks: List[str] = []
    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        window_end = start + chunk_size
        if window_end >= text_length:
            trailing_chunk = cleaned_text[start:].strip()
            if trailing_chunk:
                chunks.append(trailing_chunk)
            break

        split_offset = _find_natural_split_index(
            cleaned_text[start:window_end], chunk_size, chunk_overlap
        )
        if split_offset != -1 and split_offset > chunk_overlap:
            chunk_end = start + split_offset
        else:
            chunk_end = window_end
        chunk = cleaned_text[start:chunk_end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = chunk_end - chunk_overlap
        if next_start <= start or next_start >= text_length:
            raise RuntimeError(
                f"Chunking boundary failed to advance: start={start}, "
                f"next_start={next_start}, text_length={text_length}"
            )
        start = next_start

    return chunks


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Chunk extracted pages, tagging every chunk with its 1-indexed page number.

    Args:
        pages: List of dicts with 'page_number' and 'text'.
        chunk_size: Target size in characters (approx 500-800).
        chunk_overlap: Number of characters to overlap between adjacent chunks.

    Returns:
        List of dicts containing `chunk_id`, `page`, `text`, and `char_count`.
    """
    _validate_chunk_params(chunk_size, chunk_overlap)

    all_chunks: List[Dict[str, Any]] = []

    for page in pages:
        page_number = page.get("page_number", 1)
        raw_text = page.get("text", "")
        if not raw_text or not raw_text.strip():
            continue

        page_chunks = split_text_recursive(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, chunk_text in enumerate(page_chunks):
            all_chunks.append({
                "chunk_id": f"p{page_number}_c{chunk_index}",
                "page": page_number,
                "text": chunk_text,
                "char_count": len(chunk_text),
            })

    return all_chunks
