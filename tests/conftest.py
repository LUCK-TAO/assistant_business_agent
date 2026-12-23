"""Shared test setup that keeps test uploads out of real project data."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.auth import MemoryAuthStore
from app.dispatch import InlineIngestionDispatcher
from app.document_parser import DoclingDocumentParser
from app.ingestion import ingest_document
from app.llm import GeneratedAnswer, GeneratedClaim
from app.object_storage import MemoryObjectStore
from app.storage import LocalDocumentStore


class FakeEmbeddingProvider:
    """Tiny deterministic semantic substitute; tests never download a real model."""

    model_name = "test/fake-chinese-embedding"

    def __init__(self) -> None:
        self.passage_calls = 0

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.passage_calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> list[float]:
        if any(word in text for word in ("住宿", "酒店", "差旅", "出差", "报销")):
            return [1.0, 0.0, 0.0]
        if any(word in text for word in ("请假", "休假", "年假")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class FakeRerankerProvider:
    """Prefer passages containing the query intent's strongest word."""

    model_name = "test/fake-reranker"

    def score(self, query: str, passages: list[str]) -> list[float]:
        preferred = "住宿" if "酒店" in query else query
        return [1.0 if preferred in passage else -5.0 for passage in passages]


class FakeLLMProvider:
    """Return one grounded answer without making an external API request."""

    model_name = "test/fake-llm"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question: str, context_text: str) -> GeneratedAnswer:
        self.calls += 1
        assert question
        assert "[C1]" in context_text
        return GeneratedAnswer(
            insufficient_evidence=False,
            claims=[
                GeneratedClaim(
                    text="一线城市住宿费用上限为每晚600元。",
                    citation_ids=["C1"],
                )
            ],
        )

    def generate_general(self, question: str) -> str:
        self.calls += 1
        return f"这是模型通用知识回答：{question}"

    def rewrite_query(self, question: str, history_text: str) -> str:
        self.calls += 1
        if "上海" in question and "住宿" in history_text:
            return "上海出差住宿费用上限是多少？"
        return question


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    previous_store = app.state.document_store
    previous_provider = app.state.embedding_provider
    previous_reranker = app.state.reranker_provider
    previous_llm = app.state.llm_provider
    previous_auth = app.state.auth_store
    previous_object_store = app.state.object_store
    previous_dispatcher = app.state.ingestion_dispatcher
    app.state.document_store = LocalDocumentStore(tmp_path)
    app.state.embedding_provider = FakeEmbeddingProvider()
    app.state.reranker_provider = FakeRerankerProvider()
    app.state.llm_provider = FakeLLMProvider()
    app.state.auth_store = MemoryAuthStore(
        admin_username="admin",
        admin_password="admin-test-password",
        user_username="user",
        user_password="user-test-password",
        admin_department="executive",
        user_department="rd",
    )
    app.state.object_store = MemoryObjectStore()
    app.state.ingestion_dispatcher = InlineIngestionDispatcher(
        lambda document_id: ingest_document(
            document_id,
            app.state.document_store,
            app.state.object_store,
            DoclingDocumentParser(),
            app.state.embedding_provider,
        )
    )

    with TestClient(app) as test_client:
        login = test_client.post(
            "/auth/login",
            json={"username": "admin", "password": "admin-test-password"},
        )
        assert login.status_code == 200
        yield test_client

    app.state.document_store = previous_store
    app.state.embedding_provider = previous_provider
    app.state.reranker_provider = previous_reranker
    app.state.llm_provider = previous_llm
    app.state.auth_store = previous_auth
    app.state.object_store = previous_object_store
    app.state.ingestion_dispatcher = previous_dispatcher

