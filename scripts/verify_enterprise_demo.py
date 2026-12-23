"""Verify the installed enterprise corpus and its access boundaries."""

import os

from fastapi.testclient import TestClient

from app.main import app


def _login(client: TestClient, username: str, password: str) -> None:
    response = client.post(
        "/auth/login", json={"username": username, "password": password}
    )
    if response.status_code != 200:
        raise RuntimeError(f"Login failed for {username}: {response.status_code}")


def _query(client: TestClient, text: str) -> list[dict]:
    response = client.post(
        "/query", json={"query": text, "mode": "keyword", "top_k": 10}
    )
    if response.status_code != 200:
        raise RuntimeError(f"Query failed: {response.status_code} {response.text}")
    return response.json()["results"]


def main() -> None:
    admin_name = os.environ.get("ADMIN_USERNAME", "admin")
    admin_password = os.environ.get("ADMIN_PASSWORD", "admin")
    user_name = os.environ.get("USER_USERNAME", "user")
    user_password = os.environ.get("USER_PASSWORD", "user")

    with TestClient(app) as client:
        _login(client, admin_name, admin_password)
        documents = client.get("/documents").json()
        assert len(documents) == 14
        assert sum(not document["is_current"] for document in documents) == 1
        demos = client.get("/demo/queries").json()
        assert demos["enabled"] is True and demos["query_count"] == 10
        assert "relevant_document_ids" in demos["queries"][0]

        client.post("/auth/logout")
        _login(client, user_name, user_password)
        travel = _query(client, "北京出差住宿费每晚上限")
        travel_filenames = [result["filename"] for result in travel]
        assert any("差旅管理制度_v2" in filename for filename in travel_filenames)
        assert not any("差旅管理制度_v1" in filename for filename in travel_filenames)
        denied_salary = _query(client, "研发序列年度调薪预算池")
        assert not any("薪酬调整方案" in result["filename"] for result in denied_salary)
        polaris = _query(client, "北极星项目是做什么的")
        assert any("北极星权限平台架构" in result["filename"] for result in polaris)

        client.post("/auth/logout")
        _login(client, admin_name, admin_password)
        salary = _query(client, "研发序列年度调薪预算池")
        assert any(
            "薪酬调整方案" in result["filename"]
            and result["classification"] == "confidential"
            for result in salary
        )

    print("Verified 14 documents, current-version filtering, and user/admin access isolation.")


if __name__ == "__main__":
    main()
