"""Explainable keyword retrieval used before adding vector search."""

import re
from collections import Counter

from app.models import Document, SearchResult, TextChunk


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_-]+|[\u3400-\u9fff]+")


def search_chunks(
    query: str,
    documents_and_chunks: list[tuple[Document, list[TextChunk]]],
    top_k: int,
) -> list[SearchResult]:
    """Rank chunks by exact phrase and normalized keyword occurrence counts."""

    normalized_query = query.strip().lower()
    query_keywords = set(_keywords(normalized_query))
    results: list[SearchResult] = []

    for document, chunks in documents_and_chunks:
        for chunk in chunks:
            normalized_content = chunk.content.lower()
            content_counts = Counter(_keywords(normalized_content))
            matched = sorted(
                keyword for keyword in query_keywords if content_counts[keyword] > 0
            )
            if not matched:
                continue

            score = sum(content_counts[keyword] for keyword in matched)
            score /= len(query_keywords)
            if normalized_query in normalized_content:
                score += 2.0

            results.append(
                SearchResult(
                    document_id=document.id,
                    filename=document.filename,
                    chunk_id=chunk.id,
                    content=chunk.content,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    score=round(score, 4),
                    matched_keywords=matched,
                    block_ids=chunk.block_ids,
                    page_number=chunk.page_number,
                    bbox=chunk.bbox,
                    sheet_name=chunk.sheet_name,
                    cell_range=chunk.cell_range,
                    slide_number=chunk.slide_number,
                    source_available=document.object_key is not None,
                    source_type=document.source_type,
                    department=document.department,
                    classification=document.classification,
                    version=document.version,
                    effective_date=document.effective_date,
                )
            )

    return sorted(
        results,
        key=lambda result: (-result.score, result.filename, result.chunk_id),
    )[:top_k]


def _keywords(text: str) -> list[str]:
    """Extract English words and overlapping Chinese two-character terms."""

    keywords: list[str] = []
    for token in TOKEN_PATTERN.findall(text):
        if _is_chinese(token):
            if len(token) == 1:
                keywords.append(token)
            else:
                keywords.extend(
                    token[index : index + 2] for index in range(len(token) - 1)
                )
        else:
            keywords.append(token.lower())
    return keywords


def _is_chinese(token: str) -> bool:
    return all("\u3400" <= character <= "\u9fff" for character in token)

