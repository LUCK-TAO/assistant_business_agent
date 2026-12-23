"""Reciprocal Rank Fusion for combining lexical and dense rankings."""

from app.models import SearchResult


DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    keyword_results: list[SearchResult],
    vector_results: list[SearchResult],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
    keyword_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> list[SearchResult]:
    """Fuse rankings without adding incompatible raw retrieval scores."""

    if rrf_k < 0:
        raise ValueError("rrf_k must not be negative")
    if keyword_weight < 0 or vector_weight < 0:
        raise ValueError("retrieval weights must not be negative")
    if keyword_weight == 0 and vector_weight == 0:
        raise ValueError("at least one retrieval weight must be positive")

    scores: dict[str, float] = {}
    values: dict[str, SearchResult] = {}

    for ranking, weight in (
        (keyword_results, keyword_weight),
        (vector_results, vector_weight),
    ):
        for rank, result in enumerate(ranking, start=1):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + weight / (
                rrf_k + rank
            )
            if result.chunk_id not in values:
                values[result.chunk_id] = result
            elif result.matched_keywords:
                values[result.chunk_id] = values[result.chunk_id].model_copy(
                    update={"matched_keywords": result.matched_keywords}
                )

    ordered_ids = sorted(
        scores,
        key=lambda chunk_id: (
            -scores[chunk_id],
            values[chunk_id].filename,
            values[chunk_id].char_start,
            chunk_id,
        ),
    )[:top_k]
    return [
        values[chunk_id].model_copy(update={"score": round(scores[chunk_id], 6)})
        for chunk_id in ordered_ids
    ]
