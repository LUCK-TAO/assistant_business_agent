"""Authentication and user/admin authorization tests."""

from fastapi.testclient import TestClient


def test_guest_cannot_query_or_manage_documents(client: TestClient) -> None:
    client.post("/auth/logout")

    assert client.post("/answer", json={"query": "你好"}).status_code == 401
    assert client.get("/documents").status_code == 401


def test_regular_user_can_ask_but_cannot_manage_documents(client: TestClient) -> None:
    client.post("/auth/logout")
    login = client.post(
        "/auth/login",
        json={"username": "user", "password": "user-test-password"},
    )

    assert login.status_code == 200
    assert login.json()["role"] == "user"
    assert client.get("/auth/me").json()["username"] == "user"
    assert client.post("/answer", json={"query": "你是谁"}).status_code == 200
    assert client.get("/documents").status_code == 403


def test_admin_can_manage_documents(client: TestClient) -> None:
    response = client.get("/documents")

    assert response.status_code == 200
