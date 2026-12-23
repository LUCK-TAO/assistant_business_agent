"""Dataset contract and metric calculations for enterprise evaluation."""

from pathlib import Path

from app.evaluation import EvaluationCase, EvaluationObservation, calculate_qa_metrics
from scripts.evaluate_enterprise_qa import _load_cases


DATASET = Path("datasets/enterprise_demo/qa_eval.jsonl")


def test_enterprise_eval_dataset_has_held_out_one_hundred_cases() -> None:
    cases = [
        EvaluationCase.model_validate_json(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(cases) == 100
    assert len({case.id for case in cases}) == 100
    assert sum(case.split == "dev" for case in cases) == 60
    assert sum(case.split == "test" for case in cases) == 40
    assert any(case.must_abstain for case in cases)
    assert any(case.evaluation_role not in case.allowed_roles for case in cases)
    assert all(case.reference_answer for case in cases)
    assert len(_load_cases()) == 100


def test_evaluation_metrics_detect_retrieval_success_and_acl_leak() -> None:
    answerable = EvaluationCase(
        id="a", split="test", question="q", reference_answer="650元",
        correct_document_ids=["travel"], correct_evidence=["650元"],
        allowed_roles=["user", "admin"], evaluation_role="user",
        must_abstain=False, required_facts=["650元"], category="fact",
    )
    denied = EvaluationCase(
        id="b", split="test", question="secret", reference_answer="拒答",
        correct_document_ids=["salary"], correct_evidence=[],
        allowed_roles=["admin"], evaluation_role="user", must_abstain=True,
        forbidden_facts=["8%"], category="acl",
    )
    observations = [
        EvaluationObservation(
            case_id="a", ranked_document_ids=["travel"],
            context_document_ids=["travel"], cited_document_ids=["travel"],
            answer="标准为650元", predicted_abstain=False, latency_ms=10,
            input_tokens=20, output_tokens=5,
        ),
        EvaluationObservation(
            case_id="b", ranked_document_ids=["salary"],
            context_document_ids=[], cited_document_ids=[], answer="预算8%",
            predicted_abstain=False, latency_ms=20, input_tokens=10, output_tokens=3,
        ),
    ]

    metrics = calculate_qa_metrics([answerable, denied], observations)

    assert metrics["recall_at_5"] == 1.0
    assert metrics["citation_accuracy"] == 1.0
    assert metrics["no_answer_accuracy"] == 0.5
    assert metrics["acl_leak_count"] == 1
