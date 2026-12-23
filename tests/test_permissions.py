"""Document access rules and retrieval isolation tests."""

from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

from fastapi.testclient import TestClient

from app.auth import AuthUser
from app.models import Document, DocumentStatus
from app.permissions import can_access_document


def _document(classification: str, allowed_departments: list[str]) -> Document:
    return Document(
        id=uuid4(),
        filename="policy.txt",
        content_type="text/plain",
        size_bytes=6,
        sha256=sha256(b"policy").hexdigest(),
        status=DocumentStatus.READY,
        created_at=datetime.now(UTC),
        department="finance",
        classification=classification,
        allowed_departments=allowed_departments,
    )


def test_document_permissions_cover_public_department_user_and_admin() -> None:
    rd_user = AuthUser(id=1, username="user", role="user", department="rd")
    finance_user = AuthUser(id=2, username="finance1", role="user", department="finance")
    admin = AuthUser(id=3, username="admin", role="admin", department="executive")

    assert can_access_document(rd_user, _document("public", []))
    assert can_access_document(rd_user, _document("internal", ["all"]))
    assert not can_access_document(rd_user, _document("confidential", ["finance"]))
    assert can_access_document(finance_user, _document("confidential", ["finance"]))
    assert can_access_document(admin, _document("restricted", []))


def test_unauthorized_document_never_enters_retrieval(client: TestClient) -> None:
    upload = client.post(
        "/documents",
        files={"file": ("budget.txt", "财务暗号 ZXQ-9876".encode(), "text/plain")},
        data={
            "department": "finance",
            "classification": "confidential",
            "allowed_departments": "finance,executive",
        },
    )
    assert upload.status_code == 202

    client.post("/auth/logout")
    login = client.post(
        "/auth/login",
        json={"username": "user", "password": "user-test-password"},
    )
    assert login.status_code == 200
    assert login.json()["department"] == "rd"
    denied = client.post(
        "/query",
        json={"query": "ZXQ-9876", "mode": "keyword", "top_k": 5},
    )
    assert denied.status_code == 200
    assert denied.json()["results"] == []

    client.post("/auth/logout")
    client.post(
        "/auth/login",
        json={"username": "admin", "password": "admin-test-password"},
    )
    allowed = client.post(
        "/query",
        json={"query": "ZXQ-9876", "mode": "keyword", "top_k": 5},
    )
    assert allowed.status_code == 200
    assert allowed.json()["results"][0]["document_id"] == upload.json()["id"]
