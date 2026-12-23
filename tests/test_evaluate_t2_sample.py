import pytest

from scripts.evaluate_t2_sample import calculate_metrics


def test_calculate_document_level_metrics() -> None:
    metrics = calculate_metrics(
        ranked_document_ids=[
            ["relevant-a", "other"],
            ["other", "relevant-b"],
            ["other", "still-other"],
        ],
        relevant_document_ids=[
            {"relevant-a"},
            {"relevant-b"},
            {"missing"},
        ],
        cutoffs=(1, 5),
    )

    assert metrics == {
        "query_count": 3,
        "hit_at_1": 1,
        "hit_at_5": 2,
        "hit_at_1_rate": 0.3333,
        "hit_at_5_rate": 0.6667,
        "mrr_at_5": 0.5,
    }


def test_calculate_metrics_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        calculate_metrics([["document"]], [])
