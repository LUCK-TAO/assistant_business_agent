"""Celery tasks executed outside the FastAPI request process."""

import os
from pathlib import Path
from uuid import UUID

from app.celery_app import celery_app
from app.document_parser import DoclingDocumentParser
from app.embeddings import FastEmbedProvider
from app.ingestion import ingest_document
from app.object_storage import minio_from_env
from app.storage import LocalDocumentStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_parser: DoclingDocumentParser | None = None
_embedding_provider: FastEmbedProvider | None = None


def _worker_components(data_dir: Path) -> tuple[DoclingDocumentParser, FastEmbedProvider]:
    """Reuse heavyweight Docling and embedding models inside each worker process."""

    global _parser, _embedding_provider
    if _parser is None:
        _parser = DoclingDocumentParser()
    if _embedding_provider is None:
        model_cache = Path(
            os.environ.get("APP_MODEL_CACHE_DIR", str(data_dir / "model_cache"))
        ).resolve()
        _embedding_provider = FastEmbedProvider(model_cache)
    return _parser, _embedding_provider


@celery_app.task(name="documents.process")
def process_document_task(document_id: str) -> dict[str, str]:
    """Download one original, parse it, create chunks, then create vectors."""

    data_dir = Path(
        os.environ.get("APP_DATA_DIR", str(PROJECT_ROOT / "data"))
    ).resolve()
    parser, embedding_provider = _worker_components(data_dir)
    parsed_id = UUID(document_id)
    ingest_document(
        parsed_id,
        LocalDocumentStore(data_dir),
        minio_from_env(),
        parser,
        embedding_provider,
    )
    return {"document_id": document_id, "status": "ready"}
