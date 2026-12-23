"""Deterministic first-pass routing and retrieval relevance controls."""

from app.models import ConversationTurn, SearchResult


IDENTITY_PHRASES = ("你是谁", "介绍一下自己", "你能做什么", "你是什么助手")
REALTIME_PHRASES = (
    "最近有什么新闻",
    "最新新闻",
    "今天的新闻",
    "实时新闻",
    "现在天气",
    "今天的天气",
    "实时价格",
    "当前股价",
)
HIGH_RISK_PHRASES = (
    "公司",
    "员工",
    "制度",
    "规定",
    "政策",
    "公司制度",
    "报销",
    "差旅",
    "住宿费",
    "费用上限",
    "请假",
    "工资",
    "合同",
    "法律",
    "违法",
    "医疗",
    "诊断",
    "用药",
    "财务",
    "转账",
)
FOLLOW_UP_MARKERS = ("它", "那", "这个", "上述", "前面", "呢", "他们", "该")
MIN_VECTOR_RELEVANCE = 0.46
MIN_RERANK_RELEVANCE = -1.0
MAX_RERANK_GAP_FROM_TOP = 4.0
HIGH_CONFIDENCE_RERANK_SCORE = 2.0
HIGH_CONFIDENCE_LEAD = 4.0
MAX_DYNAMIC_CONTEXTS = 3


def classify_intent(query: str) -> str:
    normalized = "".join(query.lower().split())
    if any(phrase in normalized for phrase in IDENTITY_PHRASES):
        return "identity"
    if any(phrase in normalized for phrase in REALTIME_PHRASES) or (
        "新闻" in normalized
        and any(marker in normalized for marker in ("最近", "最新", "今天", "现在"))
    ):
        return "realtime"
    return "knowledge"


def is_high_risk_query(query: str) -> bool:
    return any(phrase in query for phrase in HIGH_RISK_PHRASES)


def should_rewrite_query(
    query: str,
    history: list[ConversationTurn],
) -> bool:
    if not history:
        return False
    compact = "".join(query.split())
    return len(compact) <= 14 or any(marker in compact for marker in FOLLOW_UP_MARKERS)


def filter_context_candidates(
    candidates: list[SearchResult],
    vector_scores_by_chunk_id: dict[str, float],
    *,
    minimum_vector_score: float = MIN_VECTOR_RELEVANCE,
) -> list[SearchResult]:
    """Remove forced nearest neighbours that are not actually relevant."""

    if not vector_scores_by_chunk_id:
        return candidates
    return [
        candidate
        for candidate in candidates
        if vector_scores_by_chunk_id.get(candidate.chunk_id, -1.0)
        >= minimum_vector_score
    ]


def select_context_candidates(
    candidates: list[SearchResult],
    *,
    mode: str,
    reranked: bool,
    requested_limit: int,
) -> list[SearchResult]:
    """Calibrate ranked candidates and dynamically keep only useful evidence.

    Cross-encoder scores are model-specific logits rather than probabilities.
    The current thresholds were calibrated on the bundled enterprise corpus and
    intentionally remain named constants so a larger evaluation set can tune them.
    """

    if not candidates:
        return []
    limit = min(requested_limit, MAX_DYNAMIC_CONTEXTS)
    top_score = candidates[0].score

    if reranked:
        floor = max(MIN_RERANK_RELEVANCE, top_score - MAX_RERANK_GAP_FROM_TOP)
        selected = [candidate for candidate in candidates if candidate.score >= floor]
        if (
            top_score >= HIGH_CONFIDENCE_RERANK_SCORE
            and (len(candidates) == 1 or top_score - candidates[1].score >= HIGH_CONFIDENCE_LEAD)
        ):
            return selected[:1]
        return selected[:limit]

    if mode == "hybrid":
        floor = top_score * 0.60
        return [candidate for candidate in candidates if candidate.score >= floor][:limit]
    if mode == "vector":
        floor = top_score - 0.12
        return [candidate for candidate in candidates if candidate.score >= floor][:limit]

    floor = max(0.15, top_score * 0.35)
    return [candidate for candidate in candidates if candidate.score >= floor][:limit]
