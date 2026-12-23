"""In-process cosine-similarity search for the first dense-vector baseline."""

from math import sqrt

from app.models import Document, SearchResult, TextChunk


def search_vectors(
    query_vector: list[float],
    indexed_documents: list[tuple[Document, list[TextChunk], list[list[float]]]],
    top_k: int,
) -> list[SearchResult]:
    """Rank every cached chunk vector by cosine similarity to the query."""

    results: list[SearchResult] = []
    for document, chunks, vectors in indexed_documents:
        if len(chunks) != len(vectors):
            continue
        for chunk, vector in zip(chunks, vectors, strict=True):
            results.append(
                SearchResult(
                    document_id=document.id,
                    filename=document.filename,
                    chunk_id=chunk.id,
                    content=chunk.content,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    score=round(_cosine_similarity(query_vector, vector), 4),
                    matched_keywords=[],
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


def deduplicate_semantic_results(
    results: list[SearchResult],
    vectors_by_chunk_id: dict[str, list[float]],
    similarity_threshold: float = 0.90,
) -> list[SearchResult]:
    """Keep the highest-ranked chunk from each near-identical semantic cluster."""

    selected: list[SearchResult] = []
    selected_vectors: list[list[float]] = []
    for result in results:
        vector = vectors_by_chunk_id.get(result.chunk_id)
        if vector and any(
            _cosine_similarity(vector, previous) >= similarity_threshold
            for previous in selected_vectors
        ):
            continue
        selected.append(result)
        if vector:
            selected_vectors.append(vector)
    return selected


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot_product = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)
