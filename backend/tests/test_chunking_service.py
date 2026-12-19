"""Unit tests for chunking_service."""

import pytest

from app.services.chunking_service import chunk_pages, split_text_recursive


def test_split_text_small():
    short_text = "This is a short paragraph that easily fits within 500 characters."
    chunks = split_text_recursive(short_text, chunk_size=650)
    assert len(chunks) == 1
    assert chunks[0] == short_text


def test_split_text_long_with_overlap():
    long_text = "Sentence number one. " * 50
    chunks = split_text_recursive(long_text, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 600


def test_chunk_pages_preserves_page_numbers():
    pages = [
        {"page_number": 1, "text": "Content on page one. " * 20},
        {"page_number": 2, "text": "Content on page two. " * 30},
    ]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=100)
    assert len(chunks) >= 2
    page_numbers = {c["page"] for c in chunks}
    assert page_numbers == {1, 2}
    assert all("chunk_id" in c for c in chunks)
    assert all("char_count" in c for c in chunks)


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_invalid_chunk_params_rejected(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        split_text_recursive("", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    with pytest.raises(ValueError):
        split_text_recursive("Some text.", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_split_text_preserves_tail_when_natural_split_shorter_than_overlap():
    # Paragraph break at offset 220 is past 40% of 500 (200) but <= overlap (300).
    tail = "FINAL_SENTINEL_TAIL"
    text = ("a" * 220) + "\n\n" + ("b" * 400) + tail
    chunks = split_text_recursive(text, chunk_size=500, chunk_overlap=300)

    assert len(chunks) >= 2
    assert chunks[-1].endswith(tail)
    # Verify contiguous coverage with no dropped text between chunks.
    assert "a" * 220 in chunks[0]
    assert "b" * 200 in "".join(chunks)


def test_split_text_prefers_later_natural_split_past_overlap():
    tail = "END_MARKER"
    text = ("a" * 220) + "\n\n" + ("b" * 200) + " " + ("c" * 200) + tail
    chunks = split_text_recursive(text, chunk_size=500, chunk_overlap=300)

    assert len(chunks) >= 2
    assert chunks[0].endswith("b" * 200)
    assert chunks[-1].endswith(tail)
