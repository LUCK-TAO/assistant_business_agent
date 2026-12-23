"""Deterministic fallback answers built directly from retrieved evidence."""

import re

from app.models import EvidenceContext, ExtractiveAnswer


SENTENCE_PATTERN = re.compile(r"[^。！？；\n]+[。！？；]?", re.MULTILINE)
TERM_PATTERN = re.compile(r"[a-zA-Z0-9_-]+|[\u3400-\u9fff]+")


def build_extractive_answer(
    query: str,
    contexts: list[EvidenceContext],
) -> ExtractiveAnswer | None:
    """Select the most query-relevant source sentence without using an LLM."""

    if not contexts:
        return None
    query_terms = _terms(query)
    ranked: list[tuple[float, int, int, str, str]] = []
    for context_index, context in enumerate(contexts):
        for sentence_index, sentence in enumerate(SENTENCE_PATTERN.findall(context.content)):
            sentence = sentence.strip()
            if not sentence:
                continue
            overlap = len(query_terms & _terms(sentence))
            score = float(overlap) - context_index * 0.25
            if any(marker in query for marker in ("多少", "多久", "几点", "几天", "几年", "几个", "日期", "时间")):
                score += 1.0 if re.search(r"\d", sentence) else 0.0
            if any(marker in query for marker in ("谁", "负责人", "审批")):
                score += 1.0 if any(
                    marker in sentence for marker in ("负责人", "主管", "批准", "审批")
                ) else 0.0
            if context.quality_level == "opinion":
                score -= 4.0
            if sentence_index == 0 and not sentence.endswith(("。", "！", "？", "；")):
                score -= 2.0
            ranked.append((score, len(sentence), context_index, sentence, context.citation_id))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    multipart = any(
        marker in query
        for marker in ("和", "以及", "分别", "哪些", "介绍", "概括", "流程", "关键信息", "三个", "要求")
    )
    selected = [ranked[0]]
    if multipart:
        selected.extend(item for item in ranked[1:] if item[0] > 0) 
        selected = selected[:3]
    selected.sort(key=lambda item: (item[2], item[3]))
    sentences = [item[3] for item in selected]
    citation_ids = list(dict.fromkeys(item[4] for item in selected))
    return ExtractiveAnswer(
        text=f"模型未启用，相关原文为：{' '.join(sentences)}",
        citation_ids=citation_ids,
    )


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in TERM_PATTERN.findall(text.lower()):
        if all("\u3400" <= character <= "\u9fff" for character in token):
            terms.update(
                token[index : index + 2]
                for index in range(max(1, len(token) - 1))
            )
        else:
            terms.add(token)
    return terms
