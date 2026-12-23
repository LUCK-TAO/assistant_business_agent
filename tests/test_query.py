"""Integration tests for the first keyword retrieval baseline."""

from fastapi.testclient import TestClient


def _upload(client: TestClient, filename: str, text: str) -> dict:
    response = client.post(
        "/documents",
        files={"file": (filename, text.encode(), "text/plain")},
    )
    assert response.status_code == 202
    return response.json()


def test_query_returns_matching_evidence_chunk(client: TestClient) -> None:
    travel = _upload(
        client,
        "travel.txt",
        "员工差旅管理制度\n\n一线城市住宿费用上限为每晚600元。",
    )
    _upload(client, "leave.txt", "员工请假需要提前提交申请。")

    response = client.post(
        "/query",
        json={"query": "住宿费用", "top_k": 5},
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["document_id"] == travel["id"]
    assert results[0]["filename"] == "travel.txt"
    assert "每晚600元" in results[0]["content"]
    assert "住宿" in results[0]["matched_keywords"]
    assert response.json()["contexts"][0]["citation_id"] == "C1"
    assert response.json()["contexts"][0]["document_id"] == travel["id"]
    assert response.json()["context_token_count"] > 0
    assert response.json()["context_text"].startswith("[C1]\n")


def test_query_without_keyword_match_returns_empty_results(client: TestClient) -> None:
    _upload(client, "travel.txt", "员工出差可以乘坐高铁。")

    response = client.post(
        "/query",
        json={"query": "量子计算", "top_k": 5},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_query_validates_top_k(client: TestClient) -> None:
    response = client.post("/query", json={"query": "制度", "top_k": 100})

    assert response.status_code == 422


def test_missing_ready_chunks_are_skipped_instead_of_crashing(client: TestClient) -> None:
    uploaded = _upload(client, "temporary.txt", "FastAPI 自动生成接口文档。")
    store = client.app.state.document_store
    (store.chunks_dir / f"{uploaded['id']}.json").unlink()

    response = client.post("/query", json={"query": "FastAPI", "top_k": 5})
    status_response = client.get(f"/documents/{uploaded['id']}/status")

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["warnings"][0]["document_id"] == uploaded["id"]
    assert status_response.json()["status"] == "failed"
    assert "检索切块缺失" in status_response.json()["failure_reason"]


def test_vector_query_matches_different_wording_and_caches_embeddings(
    client: TestClient,
) -> None:
    travel = _upload(
        client,
        "travel.txt",
        "一线城市住宿费用上限为每晚600元。",
    )
    _upload(client, "leave.txt", "员工请假需要提前提交申请。")

    first = client.post(
        "/query",
        json={"query": "出差住酒店最多能报多少钱？", "top_k": 1, "mode": "vector"},
    )
    provider = client.app.state.embedding_provider
    passage_calls_after_first_query = provider.passage_calls
    second = client.post(
        "/query",
        json={"query": "出差住酒店最多能报多少钱？", "top_k": 1, "mode": "vector"},
    )

    assert first.status_code == 200
    assert first.json()["mode"] == "vector"
    assert first.json()["embedding_model"] == provider.model_name
    assert first.json()["results"][0]["document_id"] == travel["id"]
    assert first.json()["results"][0]["matched_keywords"] == []
    assert second.status_code == 200
    assert provider.passage_calls == passage_calls_after_first_query

    embeddings_path = client.app.state.document_store.embeddings_dir / f"{travel['id']}.json"
    assert embeddings_path.exists()
    assert client.delete(f"/documents/{travel['id']}").status_code == 200
    assert not embeddings_path.exists()


def test_hybrid_query_keeps_semantic_match_when_keywords_differ(
    client: TestClient,
) -> None:
    travel = _upload(
        client,
        "travel.txt",
        "一线城市住宿费用上限为每晚600元。",
    )
    _upload(client, "leave.txt", "员工请假需要提前提交申请。")

    response = client.post(
        "/query",
        json={"query": "出差住酒店最多能报多少钱？", "top_k": 1, "mode": "hybrid"},
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "hybrid"
    assert response.json()["results"][0]["document_id"] == travel["id"]


def test_query_can_rerank_retrieved_candidates(client: TestClient) -> None:
    travel = _upload(client, "travel.txt", "住宿费用上限为每晚600元。")
    _upload(client, "other.txt", "员工出差应当遵守公司管理规定。")

    response = client.post(
        "/query",
        json={
            "query": "出差住酒店多少钱？",
            "top_k": 1,
            "mode": "hybrid",
            "rerank": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["reranker_model"] == "test/fake-reranker"
    assert response.json()["results"][0]["document_id"] == travel["id"]


def test_hybrid_query_rejects_two_zero_weights(client: TestClient) -> None:
    response = client.post(
        "/query",
        json={
            "query": "制度",
            "mode": "hybrid",
            "keyword_weight": 0,
            "vector_weight": 0,
        },
    )

    assert response.status_code == 422


def test_vector_query_does_not_put_forced_irrelevant_neighbor_in_context(
    client: TestClient,
) -> None:
    _upload(client, "travel.txt", "员工出差住宿费用上限为每晚600元。")

    response = client.post(
        "/query",
        json={"query": "量子计算原理", "mode": "vector", "top_k": 5},
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1
    assert response.json()["contexts"] == []


def test_query_returns_cited_extractive_answer_without_llm(client: TestClient) -> None:
    _upload(client, "budget.txt", "预计营业收入为4200万元，云资源成本为980万元。")

    response = client.post(
        "/query",
        json={"query": "预计营业收入是多少？", "mode": "keyword"},
    )

    assert response.status_code == 200
    extracted = response.json()["extractive_answer"]
    assert "4200万元" in extracted["text"]
    assert extracted["citation_ids"] == ["C1"]

