"""Admin-managed accounts, departments, and ACL integration tests."""

from fastapi.testclient import TestClient


def _login(client: TestClient, username: str, password: str):
    client.post("/auth/logout")
    return client.post(
        "/auth/login",
        json={"username": username, "password": password},
    )


def test_admin_can_create_update_disable_and_delete_user(
    client: TestClient,
) -> None:
    departments = client.get("/departments")
    assert departments.status_code == 200
    assert {item["code"] for item in departments.json()} >= {
        "finance",
        "rd",
        "executive",
    }

    created = client.post(
        "/admin/users",
        json={
            "username": "finance_user",
            "password": "finance-password",
            "role": "user",
            "department": "finance",
        },
    )
    assert created.status_code == 201
    user_id = created.json()["id"]
    assert created.json()["department"] == "finance"
    assert "password" not in created.json()

    duplicate = client.post(
        "/admin/users",
        json={
            "username": "finance_user",
            "password": "another-password",
            "role": "user",
            "department": "finance",
        },
    )
    assert duplicate.status_code == 409

    changed = client.patch(
        f"/admin/users/{user_id}",
        json={"department": "legal", "active": True},
    )
    assert changed.status_code == 200
    assert changed.json()["department"] == "legal"

    reset = client.post(
        f"/admin/users/{user_id}/reset-password",
        json={"password": "new-legal-password"},
    )
    assert reset.status_code == 200
    assert _login(client, "finance_user", "finance-password").status_code == 401
    assert _login(client, "finance_user", "new-legal-password").status_code == 200

    assert _login(client, "admin", "admin-test-password").status_code == 200
    disabled = client.patch(
        f"/admin/users/{user_id}",
        json={"active": False},
    )
    assert disabled.status_code == 200
    assert disabled.json()["active"] is False
    assert _login(client, "finance_user", "new-legal-password").status_code == 401

    assert _login(client, "admin", "admin-test-password").status_code == 200
    deleted = client.delete(f"/admin/users/{user_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_login_cannot_forge_department_and_regular_user_cannot_manage_accounts(
    client: TestClient,
) -> None:
    forged = client.post(
        "/auth/login",
        json={
            "username": "user",
            "password": "user-test-password",
            "department": "finance",
        },
    )
    assert forged.status_code == 422

    assert _login(client, "user", "user-test-password").status_code == 200
    assert client.get("/auth/me").json()["department"] == "rd"
    assert client.get("/departments").status_code == 403
    assert client.get("/admin/users").status_code == 403


def test_department_is_applied_before_retrieval(client: TestClient) -> None:
    created = client.post(
        "/admin/users",
        json={
            "username": "finance_reader",
            "password": "finance-reader-password",
            "role": "user",
            "department": "finance",
        },
    )
    assert created.status_code == 201

    uploaded = client.post(
        "/documents",
        files={"file": ("private-budget.txt", b"Q4 verification budget is 771234 CNY.", "text/plain")},
        data={
            "department": "finance",
            "classification": "confidential",
            "allowed_departments": "finance,executive",
            "allowed_users": "",
        },
    )
    assert uploaded.status_code == 202
    document_id = uploaded.json()["id"]

    assert _login(client, "finance_reader", "finance-reader-password").status_code == 200
    allowed = client.post(
        "/query",
        json={"query": "771234", "mode": "keyword"},
    )
    assert allowed.status_code == 200
    assert any(item["document_id"] == document_id for item in allowed.json()["results"])

    assert _login(client, "user", "user-test-password").status_code == 200
    denied = client.post(
        "/query",
        json={"query": "771234", "mode": "keyword"},
    )
    assert denied.status_code == 200
    assert denied.json()["results"] == []
    assert denied.json()["contexts"] == []
    assert "771234" not in denied.json()["context_text"]
    assert denied.json()["extractive_answer"] is None


def test_system_accounts_are_protected(client: TestClient) -> None:
    users = client.get("/admin/users").json()
    admin = next(user for user in users if user["username"] == "admin")

    assert client.delete(f"/admin/users/{admin['id']}").status_code == 400
    assert client.patch(
        f"/admin/users/{admin['id']}",
        json={"active": False},
    ).status_code == 400
    assert client.post(
        f"/admin/users/{admin['id']}/reset-password",
        json={"password": "replacement-password"},
    ).status_code == 400


def test_ui_contains_user_and_department_management(client: TestClient) -> None:
    page = client.get("/ui")

    assert page.status_code == 200
    assert 'id="user-admin-panel"' in page.text
    assert 'id="user-form"' in page.text
    assert 'id="new-user-department"' in page.text
    assert "用户与部门" in page.text
    assert ".tools{flex:1 1 0;min-height:0;overflow-y:auto" in page.text
