"""Build compact, cited context from ranked retrieval results."""

import re
from dataclasses import dataclass
from datetime import date
from math import ceil
from uuid import UUID

from app.models import BoundingBox, EvidenceContext, SearchResult


TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]|[a-zA-Z0-9_]+|[^\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")
NEAR_DUPLICATE_MIN_CHARS = 24
NEAR_DUPLICATE_THRESHOLD = 0.72
NEAR_DUPLICATE_CONTAINMENT_THRESHOLD = 0.82
MAX_MERGED_CONTEXT_TOKENS = 600
OPINION_MARKERS = (
    "网友评论",
    "有评论认为",
    "小编认为",
    "大家都表示",
    "可能会",
    "可能是",
    "还没有确认",
    "推测",
    "恐怕",
    "涉嫌",
    "应该是",
)
AUTHORITATIVE_MARKERS = (
    "人民法院",
    "人民检察院",
    "公安机关通报",
    "警方通报",
    "政府网站",
    "官方公告",
    "公司正式制度",
)


@dataclass
class _ContextDraft:
    rank: int
    document_id: UUID
    filename: str
    chunk_ids: list[str]
    content: str
    char_start: int
    char_end: int
    score: float
    quality_level: str
    quality_note: str
    source_type: str
    department: str
    classification: str
    version: int
    effective_date: date | None
    block_ids: list[str]
    page_number: int | None
    bbox: BoundingBox | None
    sheet_name: str | None
    cell_range: str | None
    slide_number: int | None
    source_available: bool


def estimate_tokens(text: str) -> int:
    """Estimate tokens without tying the pipeline to one LLM tokenizer."""

    count = 0
    for token in TOKEN_PATTERN.findall(text):
        if len(token) == 1 and "\u3400" <= token <= "\u9fff":
            count += 1
        elif token.isascii() and (token.isalnum() or "_" in token):
            count += max(1, ceil(len(token) / 4))
        else:
            count += 1
    return count


def assemble_contexts(
    candidates: list[SearchResult],
    *,
    max_contexts: int = 8,
    token_budget: int = 3000,
    max_contexts_per_document: int = 3,
) -> list[EvidenceContext]:
    """Deduplicate, merge overlaps, diversify documents, and assign C1... IDs."""

    if max_contexts < 1:
        raise ValueError("max_contexts must be positive")
    if token_budget < 1:
        raise ValueError("token_budget must be positive")
    if max_contexts_per_document < 1:
        raise ValueError("max_contexts_per_document must be positive")

    drafts: list[_ContextDraft] = []
    contexts_per_document: dict[UUID, int] = {}

    for rank, candidate in enumerate(candidates, start=1):
        overlapping = [
            draft
            for draft in drafts
            if draft.document_id == candidate.document_id
            and _ranges_overlap_or_touch(draft, candidate)
        ]
        if overlapping:
            primary = overlapping[0]
            _merge_candidate(primary, candidate, rank)
            for extra in overlapping[1:]:
                _merge_parts(
                    primary,
                    start=extra.char_start,
                    end=extra.char_end,
                    content=extra.content,
                    chunk_ids=extra.chunk_ids,
                    rank=extra.rank,
                    score=extra.score,
                )
                drafts.remove(extra)
                contexts_per_document[candidate.document_id] -= 1
            continue

        if any(_near_duplicate(candidate.content, draft.content) for draft in drafts):
            continue
        if contexts_per_document.get(candidate.document_id, 0) >= (
            max_contexts_per_document
        ):
            continue

        quality_level, quality_note = _classify_evidence(candidate.content)
        drafts.append(
            _ContextDraft(
                rank=rank,
                document_id=candidate.document_id,
                filename=candidate.filename,
                chunk_ids=[candidate.chunk_id],
                content=candidate.content,
                char_start=candidate.char_start,
                char_end=candidate.char_end,
                score=candidate.score,
                quality_level=quality_level,
                quality_note=quality_note,
                source_type=candidate.source_type,
                department=candidate.department,
                classification=candidate.classification,
                version=candidate.version,
                effective_date=candidate.effective_date,
                block_ids=list(candidate.block_ids),
                page_number=candidate.page_number,
                bbox=candidate.bbox,
                sheet_name=candidate.sheet_name,
                cell_range=candidate.cell_range,
                slide_number=candidate.slide_number,
                source_available=candidate.source_available,
            )
        )
        contexts_per_document[candidate.document_id] = (
            contexts_per_document.get(candidate.document_id, 0) + 1
        )

    contexts: list[EvidenceContext] = []
    tokens_used = 0
    for draft in sorted(drafts, key=lambda item: item.rank):
        token_count = estimate_tokens(draft.content)
        if tokens_used + token_count > token_budget:
            continue
        contexts.append(
            EvidenceContext(
                citation_id=f"C{len(contexts) + 1}",
                document_id=draft.document_id,
                filename=draft.filename,
                chunk_ids=draft.chunk_ids,
                content=draft.content,
                char_start=draft.char_start,
                char_end=draft.char_end,
                score=draft.score,
                estimated_tokens=token_count,
                quality_level=draft.quality_level,
                quality_note=draft.quality_note,
                source_type=draft.source_type,
                department=draft.department,
                classification=draft.classification,
                version=draft.version,
                effective_date=draft.effective_date,
                block_ids=draft.block_ids,
                page_number=draft.page_number,
                bbox=draft.bbox,
                sheet_name=draft.sheet_name,
                cell_range=draft.cell_range,
                slide_number=draft.slide_number,
                source_available=draft.source_available,
            )
        )
        tokens_used += token_count
        if len(contexts) == max_contexts:
            break

    return contexts


def format_contexts_for_llm(contexts: list[EvidenceContext]) -> str:
    """Render structured evidence into an explicit citation-aware prompt section."""

    sections = []
    for context in contexts:
        sections.append(
            "\n".join(
                (
                    f"[{context.citation_id}]",
                    f"filename: {context.filename}",
                    f"source: {context.source_type}; department: {context.department}; "
                    f"classification: {context.classification}; version: {context.version}; "
                    f"effective_date: {context.effective_date or 'unknown'}",
                    f"quality_note: {context.quality_note}",
                    f"text: {context.content}",
                )
            )
        )
    return "\n\n".join(sections)


def _ranges_overlap_or_touch(draft: _ContextDraft, candidate: SearchResult) -> bool:
    if draft.block_ids and candidate.block_ids and not set(draft.block_ids).intersection(candidate.block_ids):
        return False
    ranges_touch = (
        candidate.char_start <= draft.char_end + 2
        and draft.char_start <= candidate.char_end + 2
    )
    if not ranges_touch:
        return False
    return (
        estimate_tokens(draft.content) + estimate_tokens(candidate.content)
        <= MAX_MERGED_CONTEXT_TOKENS
    )


def _merge_candidate(
    draft: _ContextDraft,
    candidate: SearchResult,
    rank: int,
) -> None:
    _merge_parts(
        draft,
        start=candidate.char_start,
        end=candidate.char_end,
        content=candidate.content,
        chunk_ids=[candidate.chunk_id],
        rank=rank,
        score=candidate.score,
    )


def _merge_parts(
    draft: _ContextDraft,
    *,
    start: int,
    end: int,
    content: str,
    chunk_ids: list[str],
    rank: int,
    score: float,
) -> None:
    pieces = [
        (draft.char_start, draft.char_end, draft.content, draft.chunk_ids),
        (start, end, content, chunk_ids),
    ]
    pieces.sort(key=lambda item: (item[0], item[1]))
    left_start, left_end, left_content, left_ids = pieces[0]
    right_start, right_end, right_content, right_ids = pieces[1]
    overlap = max(0, left_end - right_start)
    separator = "" if overlap else "\n\n"
    draft.content = left_content + separator + right_content[overlap:]
    draft.char_start = left_start
    draft.char_end = max(left_end, right_end)
    draft.chunk_ids = list(dict.fromkeys(left_ids + right_ids))
    draft.rank = min(draft.rank, rank)
    draft.score = max(draft.score, score)
    draft.quality_level, draft.quality_note = _classify_evidence(draft.content)


def _near_duplicate(left: str, right: str) -> bool:
    normalized_left = _normalize_for_similarity(left)
    normalized_right = _normalize_for_similarity(right)
    if normalized_left == normalized_right:
        return True
    if min(len(normalized_left), len(normalized_right)) < NEAR_DUPLICATE_MIN_CHARS:
        return False

    left_shingles = _character_shingles(normalized_left)
    right_shingles = _character_shingles(normalized_right)
    overlap = len(left_shingles & right_shingles)
    similarity = overlap / len(left_shingles | right_shingles)
    containment = overlap / min(len(left_shingles), len(right_shingles))
    return (
        similarity >= NEAR_DUPLICATE_THRESHOLD
        or containment >= NEAR_DUPLICATE_CONTAINMENT_THRESHOLD
    )


def _character_shingles(text: str) -> set[str]:
    return {text[index : index + 3] for index in range(len(text) - 2)}


def _normalize_for_similarity(text: str) -> str:
    """Remove layout and punctuation noise before cross-document comparison."""

    without_whitespace = WHITESPACE_PATTERN.sub("", text).lower()
    return "".join(character for character in without_whitespace if character.isalnum())


def _classify_evidence(content: str) -> tuple[str, str]:
    """Return a transparent heuristic hint; this is not factual verification."""

    if any(marker in content for marker in AUTHORITATIVE_MARKERS):
        return (
            "authoritative",
            "较权威资料线索：仍需核对发布日期、发布主体和原文完整性。",
        )
    if any(marker in content for marker in OPINION_MARKERS):
        return (
            "opinion",
            "含观点或推测：不得把“可能、涉嫌、评论”等内容表述为已确认事实。",
        )
    return "general", "一般资料：回答时应保持审慎表述。"
