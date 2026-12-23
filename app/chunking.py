"""Paragraph-aware text chunking for UTF-8 TXT documents."""

from dataclasses import dataclass
from uuid import UUID

from app.models import DocumentBlock, DocumentBlockType, TextChunk


DEFAULT_MAX_CHARS = 500
DEFAULT_OVERLAP_CHARS = 50


@dataclass(frozen=True)
class _TextSpan:
    content: str
    start: int
    end: int


def chunk_text(
    document_id: UUID,
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[TextChunk]:
    """Split text by paragraphs, only hard-splitting oversized paragraphs."""

    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be between zero and max_chars")

    paragraphs = _extract_paragraphs(text)
    spans: list[_TextSpan] = []
    pending: list[_TextSpan] = []

    for paragraph in paragraphs:
        if len(paragraph.content) > max_chars:
            if pending:
                spans.append(_merge_spans(pending))
                pending = []
            spans.extend(_split_long_span(paragraph, max_chars, overlap_chars))
            continue

        candidate_length = sum(len(item.content) for item in pending)
        candidate_length += max(0, len(pending) * 2)
        candidate_length += len(paragraph.content)

        if pending and candidate_length > max_chars:
            spans.append(_merge_spans(pending))
            pending = []
        pending.append(paragraph)

    if pending:
        spans.append(_merge_spans(pending))

    return [
        TextChunk(
            id=f"{document_id}:{index}",
            document_id=document_id,
            chunk_index=index,
            content=span.content,
            char_start=span.start,
            char_end=span.end,
        )
        for index, span in enumerate(spans)
    ]


def blocks_from_text(document_id: UUID, text: str) -> list[DocumentBlock]:
    """Represent a legacy TXT file through the same block contract as Docling."""

    paragraphs = _extract_paragraphs(text)
    return [
        DocumentBlock(
            id=f"{document_id}:block:{index}",
            document_id=document_id,
            block_index=index,
            block_type=DocumentBlockType.PARAGRAPH,
            content=paragraph.content,
        )
        for index, paragraph in enumerate(paragraphs)
    ]


def chunk_blocks(
    document_id: UUID,
    blocks: list[DocumentBlock],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[TextChunk]:
    """Chunk normalized blocks while copying source-location metadata forward."""

    chunks: list[TextChunk] = []
    for block in blocks:
        block_chunks = chunk_text(
            document_id,
            block.content,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        for item in block_chunks:
            index = len(chunks)
            chunks.append(
                item.model_copy(
                    update={
                        "id": f"{document_id}:{index}",
                        "chunk_index": index,
                        "block_ids": [block.id],
                        "page_number": block.page_number,
                        "bbox": block.bbox,
                        "sheet_name": block.sheet_name,
                        "cell_range": block.cell_range,
                        "slide_number": block.slide_number,
                    }
                )
            )
    return chunks


def _extract_paragraphs(text: str) -> list[_TextSpan]:
    """Find non-empty paragraph groups while retaining source offsets."""

    paragraphs: list[_TextSpan] = []
    paragraph_start: int | None = None
    position = 0

    for line in text.splitlines(keepends=True):
        if line.strip():
            if paragraph_start is None:
                paragraph_start = position
        elif paragraph_start is not None:
            paragraphs.append(_trimmed_span(text, paragraph_start, position))
            paragraph_start = None
        position += len(line)

    if paragraph_start is not None:
        paragraphs.append(_trimmed_span(text, paragraph_start, len(text)))

    if not paragraphs and text.strip():
        paragraphs.append(_trimmed_span(text, 0, len(text)))
    return paragraphs


def _trimmed_span(text: str, start: int, end: int) -> _TextSpan:
    raw = text[start:end]
    content = raw.strip()
    leading_characters = len(raw) - len(raw.lstrip())
    return _TextSpan(
        content=content,
        start=start + leading_characters,
        end=start + leading_characters + len(content),
    )


def _merge_spans(spans: list[_TextSpan]) -> _TextSpan:
    return _TextSpan(
        content="\n\n".join(span.content for span in spans),
        start=spans[0].start,
        end=spans[-1].end,
    )


def _split_long_span(
    span: _TextSpan,
    max_chars: int,
    overlap_chars: int,
) -> list[_TextSpan]:
    pieces: list[_TextSpan] = []
    local_start = 0

    while local_start < len(span.content):
        local_end = min(local_start + max_chars, len(span.content))
        raw_piece = span.content[local_start:local_end]
        piece = raw_piece.strip()
        leading_characters = len(raw_piece) - len(raw_piece.lstrip())
        absolute_start = span.start + local_start + leading_characters
        pieces.append(
            _TextSpan(
                content=piece,
                start=absolute_start,
                end=absolute_start + len(piece),
            )
        )
        if local_end == len(span.content):
            break
        local_start = local_end - overlap_chars

    return pieces

