"""Unit tests for reciprocal rank fusion."""

from uuid import uuid4

from app.hybrid_retrieval import reciprocal_rank_fusion
from app.models import SearchResult
from app.vector_retrieval import deduplicate_semantic_results


def _result(chunk_id: str, score: float, keywords: list[str] | None = None) -> SearchResult:
    return SearchResult(
        document_id=uuid4(),
        filename=f"{chunk_id}.txt",
        chunk_id=chunk_id,
        content=chunk_id,
        char_start=0,
        char_end=1,
        score=score,
        matched_keywords=keywords or [],
    )


def test_result_present_in_both_rankings_is_promoted() -> None:
    keyword = [_result("a", 100.0), _result("b", 50.0, ["制度"])]
    vector = [_result("b", 0.9), _result("c", 0.8)]

    fused = reciprocal_rank_fusion(keyword, vector, top_k=3)

    assert [result.chunk_id for result in fused] == ["b", "a", "c"]
    assert fused[0].matched_keywords == ["制度"]


def test_rrf_uses_rank_instead_of_raw_score_scale() -> None:
    keyword = [_result("keyword-first", 10000.0)]
    vector = [_result("vector-first", 0.99)]

    fused = reciprocal_rank_fusion(keyword, vector, top_k=2)

    assert fused[0].score == fused[1].score


def test_weighted_rrf_can_prefer_vector_ranking() -> None:
    keyword = [_result("keyword-first", 10.0), _result("vector-first", 5.0)]
    vector = [_result("vector-first", 0.9), _result("keyword-first", 0.8)]

    fused = reciprocal_rank_fusion(
        keyword,
        vector,
        top_k=2,
        rrf_k=20,
        keyword_weight=0.2,
        vector_weight=0.8,
    )

    assert [result.chunk_id for result in fused] == [
        "vector-first",
        "keyword-first",
    ]


def test_rrf_rejects_two_zero_weights() -> None:
    try:
        reciprocal_rank_fusion([], [], top_k=1, keyword_weight=0, vector_weight=0)
    except ValueError as error:
        assert "at least one" in str(error)
    else:
        raise AssertionError("zero weights should be rejected")


def test_rrf_ties_use_stable_filename_order() -> None:
    later = _result("uuid-like-z", 1.0)
    earlier = _result("uuid-like-a", 1.0)
    later.filename = "z-document.txt"
    earlier.filename = "a-document.txt"

    fused = reciprocal_rank_fusion([later], [earlier], top_k=2)

    assert [result.filename for result in fused] == [
        "a-document.txt",
        "z-document.txt",
    ]


def test_semantic_context_deduplication_keeps_best_ranked_result() -> None:
    first = _result("first", 1.0)
    duplicate = _result("duplicate", 0.9)
    different = _result("different", 0.8)
    vectors = {
        first.chunk_id: [1.0, 0.0],
        duplicate.chunk_id: [0.99, 0.01],
        different.chunk_id: [0.0, 1.0],
    }

    selected = deduplicate_semantic_results(
        [first, duplicate, different],
        vectors,
    )

    assert [item.chunk_id for item in selected] == [first.chunk_id, different.chunk_id]
