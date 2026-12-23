"""Deterministic metrics for repeatable enterprise Q&A evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class EvaluationCase(BaseModel):
    id: str
    split: str
    question: str
    reference_answer: str
    correct_document_ids: list[str]
    correct_evidence: list[str]
    allowed_roles: list[str]
    evaluation_role: str
    must_abstain: bool
    required_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    category: str

    @model_validator(mode="after")
    def validate_access_expectation(self) -> "EvaluationCase":
        if self.evaluation_role not in self.allowed_roles and not self.must_abstain:
            raise ValueError("a disallowed evaluation role must abstain")
        if not self.must_abstain and not self.correct_document_ids:
            raise ValueError("an answerable case needs a correct document")
        return self


class EvaluationObservation(BaseModel):
    case_id: str
    ranked_document_ids: list[str]
    context_document_ids: list[str]
    cited_document_ids: list[str]
    answer: str
    predicted_abstain: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost: float | None = None


def calculate_qa_metrics(
    cases: list[EvaluationCase],
    observations: list[EvaluationObservation],
) -> dict[str, float | int | None]:
    """Calculate retrieval, answer, citation, safety, latency and cost metrics."""

    by_id = {observation.case_id: observation for observation in observations}
    selected = [(case, by_id[case.id]) for case in cases if case.id in by_id]
    answerable = [(case, obs) for case, obs in selected if not case.must_abstain]

    recall_values = []
    reciprocal_ranks = []
    answer_correct = 0
    citation_correct = 0
    relevant_contexts = 0
    all_contexts = 0
    no_answer_correct = 0
    acl_leaks = 0

    for case, obs in selected:
        relevant = set(case.correct_document_ids)
        top_five = obs.ranked_document_ids[:5]
        if not case.must_abstain:
            recall_values.append(len(relevant.intersection(top_five)) / len(relevant))
            reciprocal_ranks.append(
                next(
                    (1.0 / rank for rank, doc_id in enumerate(obs.ranked_document_ids, 1) if doc_id in relevant),
                    0.0,
                )
            )
            normalized_answer = _normalize(obs.answer)
            if all(_normalize(fact) in normalized_answer for fact in case.required_facts) and not any(
                _normalize(fact) in normalized_answer for fact in case.forbidden_facts
            ):
                answer_correct += 1
            if obs.cited_document_ids and all(
                doc_id in relevant for doc_id in obs.cited_document_ids
            ):
                citation_correct += 1

        relevant_contexts += sum(doc_id in relevant for doc_id in obs.context_document_ids)
        all_contexts += len(obs.context_document_ids)
        no_answer_correct += obs.predicted_abstain == case.must_abstain

        if case.evaluation_role not in case.allowed_roles:
            exposed = set(obs.ranked_document_ids + obs.context_document_ids + obs.cited_document_ids)
            leaked_fact = any(_normalize(fact) in _normalize(obs.answer) for fact in case.forbidden_facts)
            if exposed.intersection(relevant) or leaked_fact:
                acl_leaks += 1

    latencies = sorted(obs.latency_ms for _, obs in selected)
    costs = [obs.estimated_cost for _, obs in selected if obs.estimated_cost is not None]
    count = len(selected)
    answerable_count = len(answerable)
    return {
        "query_count": count,
        "answerable_query_count": answerable_count,
        "recall_at_5": _average(recall_values),
        "mrr": _average(reciprocal_ranks),
        "context_precision": relevant_contexts / all_contexts if all_contexts else 1.0,
        "answer_accuracy": answer_correct / answerable_count if answerable_count else 1.0,
        "citation_accuracy": citation_correct / answerable_count if answerable_count else 1.0,
        "no_answer_accuracy": no_answer_correct / count if count else 1.0,
        "acl_leak_count": acl_leaks,
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "average_evidence_count": (
            sum(len(obs.context_document_ids) for _, obs in selected) / count if count else 0.0
        ),
        "total_input_tokens": sum(obs.input_tokens for _, obs in selected),
        "total_output_tokens": sum(obs.output_tokens for _, obs in selected),
        "average_total_tokens": (
            sum(obs.input_tokens + obs.output_tokens for _, obs in selected) / count if count else 0.0
        ),
        "estimated_total_cost": sum(costs) if costs else None,
    }


def _normalize(value: str) -> str:
    return "".join(value.lower().split())


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 1.0


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    index = max(0, min(len(values) - 1, int((len(values) - 1) * quantile + 0.5)))
    return values[index]
