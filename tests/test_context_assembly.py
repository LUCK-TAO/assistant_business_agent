"""Unit tests for evidence context assembly."""

from uuid import UUID, uuid4

from app.context_assembly import (
    assemble_contexts,
    estimate_tokens,
    format_contexts_for_llm,
)
from app.models import SearchResult


def _result(
    document_id: UUID,
    chunk_id: str,
    content: str,
    start: int,
    end: int,
    score: float = 1.0,
) -> SearchResult:
    return SearchResult(
        document_id=document_id,
        filename=f"{document_id}.txt",
        chunk_id=chunk_id,
        content=content,
        char_start=start,
        char_end=end,
        score=score,
        matched_keywords=[],
    )


def test_overlapping_chunks_are_merged_without_repeated_text() -> None:
    document_id = uuid4()
    first = _result(document_id, "chunk-1", "甲" * 50, 0, 50, 0.9)
    second = _result(
        document_id,
        "chunk-2",
        "甲" * 10 + "乙" * 30,
        40,
        80,
        0.8,
    )

    contexts = assemble_contexts([first, second])

    assert len(contexts) == 1
    assert contexts[0].citation_id == "C1"
    assert contexts[0].chunk_ids == ["chunk-1", "chunk-2"]
    assert contexts[0].content == "甲" * 50 + "乙" * 30
    assert (contexts[0].char_start, contexts[0].char_end) == (0, 80)


def test_duplicate_content_is_kept_only_once_and_citations_are_sequential() -> None:
    duplicate = "这是一段足够长的重复内容。" * 8
    first = _result(uuid4(), "a", duplicate, 0, len(duplicate), 0.9)
    second = _result(uuid4(), "b", duplicate, 0, len(duplicate), 0.8)
    unique = _result(uuid4(), "c", "另一段独立证据。", 0, 8, 0.7)

    contexts = assemble_contexts([first, second, unique])

    assert [context.citation_id for context in contexts] == ["C1", "C2"]
    assert [context.chunk_ids for context in contexts] == [["a"], ["c"]]


def test_document_limit_and_token_budget_are_enforced() -> None:
    document_id = uuid4()
    candidates = [
        _result(document_id, "a", "甲乙丙", 0, 3),
        _result(document_id, "b", "丁戊己", 10, 13),
        _result(uuid4(), "c", "庚辛壬", 0, 3),
    ]

    contexts = assemble_contexts(
        candidates,
        max_contexts=3,
        token_budget=6,
        max_contexts_per_document=1,
    )

    assert [context.chunk_ids for context in contexts] == [["a"], ["c"]]
    assert sum(context.estimated_tokens for context in contexts) <= 6


def test_token_estimation_handles_chinese_and_english() -> None:
    assert estimate_tokens("员工 policy2026!") == 6


def test_bridge_chunk_merges_two_existing_overlapping_drafts() -> None:
    document_id = uuid4()
    first = _result(document_id, "a", "甲" * 50, 0, 50)
    third = _result(document_id, "c", "丙" * 50, 80, 130)
    bridge = _result(document_id, "b", "甲" * 10 + "乙" * 30 + "丙" * 10, 40, 90)

    contexts = assemble_contexts([first, third, bridge])

    assert len(contexts) == 1
    assert contexts[0].chunk_ids == ["a", "b", "c"]
    assert (contexts[0].char_start, contexts[0].char_end) == (0, 130)


def test_context_formatter_includes_citation_and_source_location() -> None:
    context = assemble_contexts(
        [_result(uuid4(), "chunk-a", "员工制度正文", 10, 16)]
    )[0]

    rendered = format_contexts_for_llm([context])

    assert rendered.startswith("[C1]\n")
    assert "filename:" in rendered
    assert "quality_note:" in rendered
    assert "chunk_ids:" not in rendered
    assert "document_id:" not in rendered
    assert "text: 员工制度正文" in rendered


def test_cross_document_containment_removes_reworded_duplicate() -> None:
    shared = "桂林市某小区一名女子倒车时不慎撞到自己的孩子，事故仍在调查中。"
    first = _result(uuid4(), "a", shared, 0, len(shared), 0.9)
    second_text = f"新闻摘要：{shared}"
    second = _result(uuid4(), "b", second_text, 0, len(second_text), 0.8)

    contexts = assemble_contexts([first, second])

    assert len(contexts) == 1


def test_opinion_evidence_is_labeled_for_the_model() -> None:
    content = "网友评论认为当事人可能会非常自责，目前事件仍在调查。"
    context = assemble_contexts(
        [_result(uuid4(), "a", content, 0, len(content))]
    )[0]

    assert context.quality_level == "opinion"
    assert "不得" in context.quality_note
    assert context.quality_note in format_contexts_for_llm([context])


def test_long_adjacent_chunks_are_not_merged_into_one_oversized_context() -> None:
    document_id = uuid4()
    first = _result(document_id, "a", "甲" * 400, 0, 400)
    second = _result(document_id, "b", "乙" * 400, 400, 800)

    contexts = assemble_contexts([first, second])

    assert len(contexts) == 2
    assert all(context.estimated_tokens <= 600 for context in contexts)
