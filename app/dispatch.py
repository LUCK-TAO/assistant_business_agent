"""Small dispatch boundary between FastAPI and the Celery worker."""

from typing import Protocol
from uuid import UUID


class IngestionDispatcher(Protocol):
    def enqueue(self, document_id: UUID, task_id: str) -> str:
        """Queue a document and return the external task identifier."""


class CeleryIngestionDispatcher:
    def enqueue(self, document_id: UUID, task_id: str) -> str:
        try:
            from app.tasks import process_document_task
        except ImportError as error:
            raise RuntimeError(
                "尚未安装 Celery/Redis 依赖，请执行 pip install -r requirements.txt。"
            ) from error
        result = process_document_task.apply_async(args=[str(document_id)], task_id=task_id)
        return str(result.id)


class InlineIngestionDispatcher:
    """Synchronous adapter for unit tests and explicit local troubleshooting."""

    def __init__(self, callback) -> None:
        self.callback = callback

    def enqueue(self, document_id: UUID, task_id: str) -> str:
        self.callback(document_id)
        return task_id
