"""Tests for grounded DeepSeek answer generation and citation safety."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.llm import (
    DeepSeekProvider,
    GeneratedAnswer,
    GeneratedClaim,
    LLMConfigurationError,
)


def _upload_policy(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={
            "file": (
                "travel.txt",
                "一线城市住宿费用上限为每晚600元。".encode(),
                "text/plain",
            )
        },
    )
    assert response.status_code == 202


def test_answer_returns_grounded_claim_and_retrieval_trace(client: TestClient) -> None:
    _upload_policy(client)

    response = client.post(
        "/answer",
        json={"query": "住宿费用", "mode": "keyword", "top_k": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "test/fake-llm"
    assert body["insufficient_evidence"] is False
    assert body["claims"][0]["citation_ids"] == ["C1"]
    assert body["answer"].endswith("[C1]")
    assert body["retrieval"]["contexts"][0]["citation_id"] == "C1"


def test_answer_does_not_call_model_when_retrieval_is_empty(client: TestClient) -> None:
    _upload_policy(client)

    response = client.post(
        "/answer",
        json={"query": "量子计算", "mode": "keyword", "answer_mode": "strict"},
    )

    assert response.status_code == 200
    assert response.json()["insufficient_evidence"] is True
    assert response.json()["model"] is None
    assert client.app.state.llm_provider.calls == 0


def test_answer_rejects_model_citation_not_in_context(client: TestClient) -> None:
    class InvalidCitationLLM:
        model_name = "test/invalid-citation"

        def generate(self, question: str, context_text: str) -> GeneratedAnswer:
            return GeneratedAnswer(
                insufficient_evidence=False,
                claims=[GeneratedClaim(text="编造结论", citation_ids=["C99"])],
            )

    _upload_policy(client)
    client.app.state.llm_provider = InvalidCitationLLM()

    response = client.post(
        "/answer",
        json={"query": "住宿费用", "mode": "keyword"},
    )

    assert response.status_code == 502
    assert "C99" in response.json()["detail"]


def test_identity_question_is_answered_without_searching_documents(client: TestClient) -> None:
    response = client.post("/answer", json={"query": "你是谁"})

    assert response.status_code == 200
    assert response.json()["intent"] == "identity"
    assert response.json()["answer_source"] == "system"
    assert response.json()["retrieval"]["contexts"] == []
    assert client.app.state.llm_provider.calls == 0


def test_realtime_question_explains_missing_live_search(client: TestClient) -> None:
    response = client.post("/answer", json={"query": "最近有什么新闻"})

    assert response.status_code == 200
    assert response.json()["intent"] == "realtime"
    assert "实时网络搜索" in response.json()["answer"]


def test_knowledge_first_falls_back_to_labeled_model_knowledge(
    client: TestClient,
) -> None:
    response = client.post(
        "/answer",
        json={"query": "量子计算是什么", "mode": "vector"},
    )

    assert response.status_code == 200
    assert response.json()["answer_source"] == "model_general"
    assert response.json()["intent"] == "general"
    assert "模型通用知识回答" in response.json()["answer"]
    assert response.json()["claims"] == []
    assert response.json()["retrieval"]["results"] == []
    assert response.json()["retrieval"]["contexts"] == []
    assert response.json()["retrieval"]["context_token_count"] == 0


def test_follow_up_is_rewritten_with_recent_conversation(client: TestClient) -> None:
    _upload_policy(client)
    response = client.post(
        "/answer",
        json={
            "query": "那上海呢？",
            "mode": "keyword",
            "conversation_history": [
                {"role": "user", "content": "北京出差住宿标准是多少？"},
                {"role": "assistant", "content": "住宿费用有上限。"},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["rewritten_query"] == "上海出差住宿费用上限是多少？"
    assert response.json()["retrieval"]["query"] == "上海出差住宿费用上限是多少？"


def test_deepseek_provider_requires_api_key() -> None:
    provider = DeepSeekProvider(api_key="请在这里粘贴你的APIKey")

    with pytest.raises(LLMConfigurationError):
        provider.generate("问题", "[C1]\ntext: 证据")


def test_deepseek_provider_uses_json_mode_and_current_model() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "insufficient_evidence": False,
                                    "claims": [
                                        {
                                            "text": "制度规定如此。",
                                            "citation_ids": ["C1"],
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    provider = DeepSeekProvider(
        api_key="test-secret",
        transport=httpx.MockTransport(handler),
    )
    answer = provider.generate("问题", "[C1]\ntext: 制度规定如此。")

    request_body = captured["body"]
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["authorization"] == "Bearer test-secret"
    assert request_body["model"] == "deepseek-v4-flash"
    assert request_body["response_format"] == {"type": "json_object"}
    assert request_body["thinking"] == {"type": "disabled"}
    assert answer.claims[0].citation_ids == ["C1"]
