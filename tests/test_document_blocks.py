"""Unit tests for parser-independent blocks and ingestion states."""

from pathlib import Path
from uuid import uuid4

from app.chunking import blocks_from_text, chunk_blocks
from app.document_parser import DoclingDocumentParser
from app.ingestion import ingest_document
from app.models import Document, DocumentStatus
from app.object_storage import MemoryObjectStore
from app.storage import LocalDocumentStore
import pytest


class TinyEmbeddingProvider:
    model_name = "test/tiny"

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]


class BrokenParser:
    def parse(self, document_id, filename, content):
        raise ValueError("模拟解析失败")


def test_text_blocks_round_trip_and_keep_chunk_provenance(tmp_path: Path) -> None:
    document_id = uuid4()
    blocks = blocks_from_text(document_id, "第一段。\n\n第二段。")
    chunks = chunk_blocks(document_id, blocks)
    store = LocalDocumentStore(tmp_path)

    store.save_blocks(document_id, blocks)
    store.save_chunks(document_id, chunks)

    assert [block.content for block in store.read_blocks(document_id)] == ["第一段。", "第二段。"]
    assert store.read_chunks(document_id)[0].block_ids == [blocks[0].id]


def test_ingestion_reaches_ready_and_creates_all_artifacts(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    document_id = uuid4()
    content = "员工手册\n\n食堂每天十一点半开门。".encode()
    store = LocalDocumentStore(tmp_path)
    objects = MemoryObjectStore()
    object_key = f"originals/{document_id}/handbook.txt"
    document = Document(
        id=document_id,
        filename="handbook.txt",
        content_type="text/plain",
        size_bytes=len(content),
        sha256="0" * 64,
        status=DocumentStatus.UPLOADED,
        object_key=object_key,
        created_at=datetime.now(UTC),
    )
    store.create(document)
    objects.put(object_key, content, "text/plain")

    ingest_document(
        document_id,
        store,
        objects,
        DoclingDocumentParser(),
        TinyEmbeddingProvider(),
    )

    ready = store.get(document_id)
    assert ready is not None
    assert ready.status == DocumentStatus.READY
    assert ready.parser_name == "native-text"
    assert ready.block_count == 2
    assert ready.chunk_count == 2
    assert store.read_blocks(document_id)
    assert store.read_chunks(document_id)
    assert store.read_embeddings(ready, "test/tiny") is not None


def test_ingestion_failure_is_visible_in_document_status(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    document_id = uuid4()
    content = b"broken"
    object_key = f"originals/{document_id}/broken.pdf"
    store = LocalDocumentStore(tmp_path)
    objects = MemoryObjectStore()
    store.create(
        Document(
            id=document_id,
            filename="broken.pdf",
            content_type="application/pdf",
            size_bytes=len(content),
            sha256="1" * 64,
            status=DocumentStatus.UPLOADED,
            object_key=object_key,
            created_at=datetime.now(UTC),
        )
    )
    objects.put(object_key, content, "application/pdf")

    with pytest.raises(ValueError, match="模拟解析失败"):
        ingest_document(
            document_id,
            store,
            objects,
            BrokenParser(),
            TinyEmbeddingProvider(),
        )

    failed = store.get(document_id)
    assert failed is not None
    assert failed.status == DocumentStatus.FAILED
    assert failed.failure_reason == "模拟解析失败"
