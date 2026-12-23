"""Behavior tests for local TXT document upload and lookup."""

from hashlib import sha256

from fastapi.testclient import TestClient


def test_upload_and_query_text_document(client: TestClient) -> None:
    content = "这是第一份知识库文档。".encode()

    upload_response = client.post(
        "/documents",
        files={"file": ("guide.txt", content, "text/plain")},
    )

    assert upload_response.status_code == 202
    uploaded = upload_response.json()
    assert uploaded["filename"] == "guide.txt"
    assert uploaded["size_bytes"] == len(content)
    assert uploaded["sha256"] == sha256(content).hexdigest()
    assert uploaded["status"] == "ready"
    assert uploaded["chunk_count"] == 1

    document_id = uploaded["id"]
    detail_response = client.get(f"/documents/{document_id}")
    status_response = client.get(f"/documents/{document_id}/status")
    chunks_response = client.get(f"/documents/{document_id}/chunks")
    list_response = client.get("/documents")

    assert detail_response.status_code == 200
    assert detail_response.json()["id"] == document_id
    assert status_response.json() == {
        "document_id": document_id,
        "status": "ready",
        "failure_reason": None,
        "ingestion_task_id": uploaded["ingestion_task_id"],
    }
    assert chunks_response.status_code == 200
    assert chunks_response.json()[0]["content"] == content.decode()
    assert chunks_response.json()[0]["document_id"] == document_id
    assert [document["id"] for document in list_response.json()] == [document_id]


def test_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("malware.exe", b"not executable", "application/octet-stream")},
    )

    assert response.status_code == 415


def test_rejects_duplicate_file_content(client: TestClient) -> None:
    content = "相同内容只能上传一次。".encode()
    first = client.post(
        "/documents",
        files={"file": ("first.txt", content, "text/plain")},
    )
    second = client.post(
        "/documents",
        files={"file": ("renamed.txt", content, "text/plain")},
    )

    assert first.status_code == 202
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "duplicate_document"
    assert second.json()["detail"]["existing_document_id"] == first.json()["id"]
    assert len(client.get("/documents").json()) == 1


def test_chinese_ui_is_available(client: TestClient) -> None:
    response = client.get("/ui")

    assert response.status_code == 200
    assert "企业知识库助手" in response.text
    assert "多格式异步入库" in response.text
    assert "文档库" in response.text
    assert "method: 'DELETE'" in response.text
    assert "mode: 'hybrid'" in response.text
    assert "demo.replaceChildren(first)" in response.text
    assert "knowledge-assistant-settings-v1:" in response.text
    assert "local?.text" in response.text
    assert "开发者接口文档" in response.text
    assert "id=\"top-k\"" not in response.text
    assert "<pre" not in response.text


def test_delete_document_removes_all_data_and_allows_reupload(
    client: TestClient,
) -> None:
    content = "删除后应该可以重新上传。".encode()
    first = client.post(
        "/documents",
        files={"file": ("delete-me.txt", content, "text/plain")},
    )
    document_id = first.json()["id"]
    store = client.app.state.document_store
    object_store = client.app.state.object_store
    object_key = first.json()["object_key"]

    delete_response = client.delete(f"/documents/{document_id}")

    assert delete_response.status_code == 200
    assert delete_response.json() == {
        "document_id": document_id,
        "filename": "delete-me.txt",
        "deleted": True,
    }
    assert client.get("/documents").json() == []
    assert not (store.uploads_dir / f"{document_id}.txt").exists()
    assert not (store.chunks_dir / f"{document_id}.json").exists()
    assert object_key not in object_store.objects

    second = client.post(
        "/documents",
        files={"file": ("delete-me.txt", content, "text/plain")},
    )
    assert second.status_code == 202
    assert second.json()["id"] != document_id


def test_delete_unknown_document_returns_not_found(client: TestClient) -> None:
    response = client.delete(
        "/documents/00000000-0000-0000-0000-000000000000"
    )

    assert response.status_code == 404


def test_rejects_empty_text_file(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400


def test_rejects_non_utf8_text(client: TestClient) -> None:
    response = client.post(
        "/documents",
        files={"file": ("legacy.txt", b"\xff\xfe", "text/plain")},
    )

    assert response.status_code == 422


def test_unknown_document_returns_not_found(client: TestClient) -> None:
    response = client.get("/documents/00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404


def test_authorized_user_gets_original_source_redirect(client: TestClient) -> None:
    uploaded = client.post(
        "/documents",
        files={"file": ("source.txt", "原文".encode(), "text/plain")},
    ).json()

    response = client.get(
        f"/documents/{uploaded['id']}/source",
        follow_redirects=False,
    )

    assert response.status_code == 307
    assert response.headers["location"].endswith(uploaded["object_key"])
