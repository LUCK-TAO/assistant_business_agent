"""Tests for the smallest system endpoints."""

from fastapi.testclient import TestClient

from app.main import app, get_readiness_checker
from app.models import HealthComponentResponse, ReadinessResponse


class FakeReadinessChecker:
    def __init__(self, *, ready: bool) -> None:
        self.ready = ready

    def check(self) -> ReadinessResponse:
        component_status = "ok" if self.ready else "unavailable"
        return ReadinessResponse(
            status="ready" if self.ready else "not_ready",
            checked_at="2026-09-07T00:00:00Z",
            components={
                "celery": HealthComponentResponse(
                    status=component_status,
                    latency_ms=1.25,
                    detail=(
                        "Celery worker 可以正常响应"
                        if self.ready
                        else "没有检测到可用的 Celery worker"
                    ),
                )
            },
        )


def test_health_check(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_liveness_check(client: TestClient) -> None:
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_readiness_returns_200_when_dependencies_are_ready(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_readiness_checker] = lambda: FakeReadinessChecker(
        ready=True
    )
    try:
        response = client.get("/health/ready")
    finally:
        app.dependency_overrides.pop(get_readiness_checker, None)

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["components"]["celery"]["status"] == "ok"


def test_readiness_returns_503_when_a_dependency_is_unavailable(
    client: TestClient,
) -> None:
    app.dependency_overrides[get_readiness_checker] = lambda: FakeReadinessChecker(
        ready=False
    )
    try:
        response = client.get("/health/ready")
    finally:
        app.dependency_overrides.pop(get_readiness_checker, None)

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["components"]["celery"] == {
        "status": "unavailable",
        "latency_ms": 1.25,
        "detail": "没有检测到可用的 Celery worker",
    }


def test_root_points_to_api_docs(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_demo_queries_are_hidden_without_t2_documents(client: TestClient) -> None:
    response = client.get("/demo/queries")

    assert response.status_code == 200
    assert response.json() == {"enabled": False, "queries": []}


