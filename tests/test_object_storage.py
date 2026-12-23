"""Contract tests for the MinIO adapter without a running server."""

from app.object_storage import MinioObjectStore


class FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.closed = False
        self.released = False

    def read(self) -> bytes:
        return self.content

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


class FakeMinioClient:
    def __init__(self) -> None:
        self.created = False
        self.objects: dict[str, bytes] = {}
        self.last_response: FakeResponse | None = None
        self.last_expiry = None

    def bucket_exists(self, bucket: str) -> bool:
        return self.created

    def list_buckets(self) -> list[object]:
        return []

    def make_bucket(self, bucket: str) -> None:
        self.created = True

    def put_object(self, bucket: str, key: str, data, length: int, content_type: str):
        self.objects[key] = data.read(length)

    def get_object(self, bucket: str, key: str) -> FakeResponse:
        self.last_response = FakeResponse(self.objects[key])
        return self.last_response

    def remove_object(self, bucket: str, key: str) -> None:
        self.objects.pop(key, None)

    def presigned_get_object(self, bucket: str, key: str, expires) -> str:
        self.last_expiry = expires
        return f"https://minio.test/{bucket}/{key}"


def test_minio_adapter_manages_original_and_short_lived_url() -> None:
    store = MinioObjectStore("unused", "key", "secret", "documents")
    client = FakeMinioClient()
    store._client = client

    store.healthcheck()

    store.put("originals/1/file.pdf", b"pdf", "application/pdf")
    assert client.created is True
    assert store.get("originals/1/file.pdf") == b"pdf"
    assert client.last_response is not None
    assert client.last_response.closed is True
    assert client.last_response.released is True
    assert store.presigned_get_url("originals/1/file.pdf").endswith("originals/1/file.pdf")
    assert client.last_expiry.total_seconds() == 600
    store.delete("originals/1/file.pdf")
    assert client.objects == {}
