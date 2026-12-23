"""Object-storage boundary for original uploads."""

from io import BytesIO
from datetime import timedelta
from os import environ
from typing import Protocol


class ObjectStore(Protocol):
    def healthcheck(self) -> None: ...
    def put(self, object_key: str, content: bytes, content_type: str) -> None: ...
    def get(self, object_key: str) -> bytes: ...
    def delete(self, object_key: str) -> None: ...
    def presigned_get_url(self, object_key: str) -> str: ...


class MinioObjectStore:
    """Store originals in an S3-compatible MinIO bucket."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        *,
        secure: bool = False,
    ) -> None:
        self.bucket = bucket
        self.endpoint = endpoint
        self.access_key = access_key
        self.secret_key = secret_key
        self.secure = secure
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from minio import Minio
            except ImportError as error:
                raise RuntimeError(
                    "尚未安装 MinIO Python SDK，请执行 pip install -r requirements.txt。"
                ) from error
            self._client = Minio(
                self.endpoint,
                access_key=self.access_key,
                secret_key=self.secret_key,
                secure=self.secure,
            )
        return self._client

    def ensure_bucket(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def healthcheck(self) -> None:
        """Verify that MinIO is reachable and the configured credentials work."""

        self.client.list_buckets()

    def put(self, object_key: str, content: bytes, content_type: str) -> None:
        self.ensure_bucket()
        self.client.put_object(
            self.bucket,
            object_key,
            BytesIO(content),
            length=len(content),
            content_type=content_type,
        )

    def get(self, object_key: str) -> bytes:
        response = self.client.get_object(self.bucket, object_key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def delete(self, object_key: str) -> None:
        self.client.remove_object(self.bucket, object_key)

    def presigned_get_url(self, object_key: str) -> str:
        return self.client.presigned_get_object(
            self.bucket,
            object_key,
            expires=timedelta(minutes=10),
        )


class MemoryObjectStore:
    """Deterministic test double; never used for production originals."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def healthcheck(self) -> None:
        return None

    def put(self, object_key: str, content: bytes, content_type: str) -> None:
        self.objects[object_key] = content

    def get(self, object_key: str) -> bytes:
        return self.objects[object_key]

    def delete(self, object_key: str) -> None:
        self.objects.pop(object_key, None)

    def presigned_get_url(self, object_key: str) -> str:
        return f"https://object-store.test/{object_key}"


def minio_from_env() -> MinioObjectStore:
    return MinioObjectStore(
        endpoint=environ.get("MINIO_ENDPOINT", "127.0.0.1:9000"),
        access_key=environ.get("MINIO_ACCESS_KEY", "knowledge-assistant"),
        secret_key=environ.get("MINIO_SECRET_KEY", "change-this-minio-secret"),
        bucket=environ.get("MINIO_BUCKET", "enterprise-documents"),
        secure=environ.get("MINIO_SECURE", "false").lower() == "true",
    )
