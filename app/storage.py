"""Local storage used by the first document-upload milestone.

The storage interface is deliberately isolated from the API routes.  A later
milestone can replace it with PostgreSQL and MinIO without changing the HTTP
contract learned in this step.
"""

import json
from pathlib import Path
from threading import RLock
from uuid import UUID

from app.models import (
    Document,
    DocumentBlock,
    DocumentEmbeddings,
    DocumentStatus,
    TextChunk,
)


class DuplicateDocumentError(Exception):
    """Raised when an available document already has the same content hash."""

    def __init__(self, existing_document: Document) -> None:
        self.existing_document = existing_document
        super().__init__(f"Duplicate document: {existing_document.id}")


class LocalDocumentStore:
    """Persist document content and metadata inside one local directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.uploads_dir = root / "uploads"
        self.chunks_dir = root / "chunks"
        self.blocks_dir = root / "blocks"
        self.embeddings_dir = root / "embeddings"
        self.metadata_path = root / "documents.json"
        self._lock = RLock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.blocks_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        document: Document,
        content: bytes,
        chunks: list[TextChunk],
    ) -> None:
        """Save content first, then atomically replace the metadata file."""

        with self._lock:
            documents = self._load_all()
            duplicate: Document | None = None
            metadata_changed = False

            # Prefer the newest usable copy when historical duplicates exist.
            for existing in reversed(documents):
                if existing.sha256 != document.sha256:
                    continue
                existing_content = self.uploads_dir / f"{existing.id}.txt"
                if existing.status == DocumentStatus.READY and existing_content.exists():
                    duplicate = existing
                    break
                if existing.status == DocumentStatus.READY:
                    existing.status = DocumentStatus.FAILED
                    existing.failure_reason = (
                        "文档元数据存在，但原始 TXT 文件缺失。请重新上传该文档。"
                    )
                    metadata_changed = True

            if metadata_changed:
                self._write_all(documents)
            if duplicate is not None:
                raise DuplicateDocumentError(duplicate)

            content_path = self.uploads_dir / f"{document.id}.txt"
            content_path.write_bytes(content)
            self.save_chunks(document.id, chunks)

            documents.append(document)
            self._write_all(documents)

    def create(self, document: Document) -> None:
        """Create metadata for an object-store upload before work is queued."""

        with self._lock:
            documents = self._load_all()
            duplicate = next(
                (
                    item
                    for item in reversed(documents)
                    if item.sha256 == document.sha256
                    and item.status != DocumentStatus.FAILED
                ),
                None,
            )
            if duplicate is not None:
                raise DuplicateDocumentError(duplicate)
            documents.append(document)
            self._write_all(documents)

    def list_all(self) -> list[Document]:
        """Return newest documents first."""

        with self._lock:
            return sorted(
                self._load_all(),
                key=lambda document: document.created_at,
                reverse=True,
            )

    def get(self, document_id: UUID) -> Document | None:
        """Find one document by its stable identifier."""

        with self._lock:
            return next(
                (
                    document
                    for document in self._load_all()
                    if document.id == document_id
                ),
                None,
            )

    def delete(self, document_id: UUID) -> Document | None:
        """Remove metadata, original content, and chunks for one document."""

        with self._lock:
            documents = self._load_all()
            document = next(
                (item for item in documents if item.id == document_id),
                None,
            )
            if document is None:
                return None

            remaining = [item for item in documents if item.id != document_id]
            self._write_all(remaining)

            content_path = self.uploads_dir / f"{document_id}.txt"
            chunks_path = self.chunks_dir / f"{document_id}.json"
            blocks_path = self.blocks_dir / f"{document_id}.json"
            embeddings_path = self.embeddings_dir / f"{document_id}.json"
            content_path.unlink(missing_ok=True)
            chunks_path.unlink(missing_ok=True)
            blocks_path.unlink(missing_ok=True)
            embeddings_path.unlink(missing_ok=True)
            return document

    def read_content(self, document_id: UUID) -> str:
        """Read one stored UTF-8 document."""

        content_path = self.uploads_dir / f"{document_id}.txt"
        return content_path.read_text(encoding="utf-8")

    def read_chunks(self, document_id: UUID) -> list[TextChunk]:
        """Load persisted searchable chunks, or return an empty legacy result."""

        chunks_path = self.chunks_dir / f"{document_id}.json"
        if not chunks_path.exists():
            return []
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return [TextChunk.model_validate(item) for item in raw_chunks]

    def save_chunks(self, document_id: UUID, chunks: list[TextChunk]) -> None:
        """Persist chunks separately from document metadata."""

        chunks_path = self.chunks_dir / f"{document_id}.json"
        temporary_path = chunks_path.with_suffix(".tmp")
        payload = [chunk.model_dump(mode="json") for chunk in chunks]
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(chunks_path)

    def read_blocks(self, document_id: UUID) -> list[DocumentBlock]:
        """Load parser-independent blocks in their original reading order."""

        blocks_path = self.blocks_dir / f"{document_id}.json"
        if not blocks_path.exists():
            return []
        raw_blocks = json.loads(blocks_path.read_text(encoding="utf-8"))
        return [DocumentBlock.model_validate(item) for item in raw_blocks]

    def save_blocks(self, document_id: UUID, blocks: list[DocumentBlock]) -> None:
        """Atomically persist normalized blocks separately from search chunks."""

        blocks_path = self.blocks_dir / f"{document_id}.json"
        temporary_path = blocks_path.with_suffix(".tmp")
        payload = [block.model_dump(mode="json") for block in blocks]
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(blocks_path)

    def read_embeddings(
        self,
        document: Document,
        model_name: str,
    ) -> DocumentEmbeddings | None:
        """Load vectors only when both document content and model still match."""

        with self._lock:
            embeddings_path = self.embeddings_dir / f"{document.id}.json"
            if not embeddings_path.exists():
                return None
            value = DocumentEmbeddings.model_validate_json(
                embeddings_path.read_text(encoding="utf-8")
            )
            if value.content_sha256 != document.sha256 or value.model_name != model_name:
                return None
            return value

    def save_embeddings(self, embeddings: DocumentEmbeddings) -> None:
        """Atomically persist dense vectors for one document."""

        with self._lock:
            embeddings_path = self.embeddings_dir / f"{embeddings.document_id}.json"
            temporary_path = embeddings_path.with_suffix(".tmp")
            temporary_path.write_text(
                embeddings.model_dump_json(indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(embeddings_path)

    def update_chunk_count(self, document_id: UUID, chunk_count: int) -> None:
        """Keep metadata consistent when an older upload is lazily chunked."""

        with self._lock:
            documents = self._load_all()
            for document in documents:
                if document.id == document_id:
                    document.chunk_count = chunk_count
                    self._write_all(documents)
                    return

    def update_task_id(self, document_id: UUID, task_id: str) -> None:
        """Attach the queue identifier without changing ingestion state."""

        with self._lock:
            documents = self._load_all()
            for document in documents:
                if document.id == document_id:
                    document.ingestion_task_id = task_id
                    self._write_all(documents)
                    return

    def mark_failed(self, document_id: UUID, reason: str) -> None:
        """Persist a document-level failure without breaking other documents."""

        with self._lock:
            documents = self._load_all()
            for document in documents:
                if document.id == document_id:
                    document.status = DocumentStatus.FAILED
                    document.failure_reason = reason
                    self._write_all(documents)
                    return

    def update_processing(
        self,
        document_id: UUID,
        status: DocumentStatus,
        *,
        failure_reason: str | None = None,
        parser_name: str | None = None,
        block_count: int | None = None,
        chunk_count: int | None = None,
        page_count: int | None = None,
    ) -> Document | None:
        """Persist one ingestion transition and its observable progress fields."""

        with self._lock:
            documents = self._load_all()
            for document in documents:
                if document.id != document_id:
                    continue
                document.status = status
                document.failure_reason = failure_reason
                if parser_name is not None:
                    document.parser_name = parser_name
                if block_count is not None:
                    document.block_count = block_count
                if chunk_count is not None:
                    document.chunk_count = chunk_count
                if page_count is not None:
                    document.page_count = page_count
                self._write_all(documents)
                return document
        return None


    def _load_all(self) -> list[Document]:
        if not self.metadata_path.exists():
            return []

        raw_documents = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        return [Document.model_validate(item) for item in raw_documents]

    def _write_all(self, documents: list[Document]) -> None:
        temporary_path = self.metadata_path.with_suffix(".tmp")
        payload = [document.model_dump(mode="json") for document in documents]
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(self.metadata_path)

