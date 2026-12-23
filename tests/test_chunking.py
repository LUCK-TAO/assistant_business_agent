"""Unit tests for paragraph-aware TXT chunking."""

from uuid import uuid4

from app.chunking import chunk_text


def test_short_paragraphs_are_kept_together() -> None:
    text = "第一段内容。\n\n第二段内容。"

    chunks = chunk_text(uuid4(), text, max_chars=100, overlap_chars=10)

    assert len(chunks) == 1
    assert chunks[0].content == text
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(text)


def test_long_paragraph_is_split_with_overlap() -> None:
    text = "甲" * 120

    chunks = chunk_text(uuid4(), text, max_chars=50, overlap_chars=10)

    assert [len(chunk.content) for chunk in chunks] == [50, 50, 40]
    assert chunks[0].content[-10:] == chunks[1].content[:10]
    assert chunks[1].content[-10:] == chunks[2].content[:10]

