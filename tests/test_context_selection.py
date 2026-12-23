"""Confidence gating for evidence sent to the answer model."""

from uuid import uuid4

from app.answer_routing import select_context_candidates
from app.models import SearchResult


def _result(score: float, filename: str) -> SearchResult:
    document_id = uuid4()
    return SearchResult(
        document_id=document_id,
        filename=filename,
        chunk_id=f"{document_id}:0",
        content=filename,
        char_start=0,
        char_end=len(filename),
        score=score,
        matched_keywords=[],
    )


def test_high_confidence_rerank_stops_after_dominant_top_result() -> None:
    candidates = [
        _result(5.02, "预算预测"),
        _result(-4.32, "薪酬方案"),
        _result(-4.55, "市场计划"),
    ]

    selected = select_context_candidates(
        candidates, mode="hybrid", reranked=True, requested_limit=5
    )

    assert [result.filename for result in selected] == ["预算预测"]


def test_rerank_keeps_second_cross_document_evidence_within_relative_gap() -> None:
    candidates = [
        _result(3.29, "项目代号词汇表"),
        _result(-0.15, "北极星架构"),
        _result(-4.84, "市场计划"),
    ]

    selected = select_context_candidates(
        candidates, mode="hybrid", reranked=True, requested_limit=5
    )

    assert [result.filename for result in selected] == ["项目代号词汇表", "北极星架构"]


def test_irrelevant_negative_rerank_results_are_removed() -> None:
    candidates = [_result(-4.76, "群聊"), _result(-6.24, "架构")]

    selected = select_context_candidates(
        candidates, mode="hybrid", reranked=True, requested_limit=5
    )

    assert selected == []
