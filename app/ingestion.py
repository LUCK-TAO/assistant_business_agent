"""Parsing, chunking, and vector indexing orchestration."""

from uuid import UUID

from app.chunking import chunk_blocks
from app.document_parser import DocumentParser
from app.embeddings import EmbeddingProvider
from app.models import DocumentEmbeddings, DocumentStatus
from app.object_storage import ObjectStore
from app.storage import LocalDocumentStore


def ingest_document(
    document_id: UUID,
    store: LocalDocumentStore,
    object_store: ObjectStore,
    parser: DocumentParser,
    embedding_provider: EmbeddingProvider,
) -> None:
    """Run the observable uploaded -> parsing -> indexing -> ready pipeline."""

    document = store.get(document_id)
    if document is None:
        raise ValueError(f"文档不存在：{document_id}")
    if not document.object_key:
        raise ValueError("文档没有对象存储键。")
    try:
        store.update_processing(document_id, DocumentStatus.PARSING)
        original = object_store.get(document.object_key)
        parsed = parser.parse(document_id, document.filename, original)
        store.save_blocks(document_id, parsed.blocks)

        store.update_processing(
            document_id,
            DocumentStatus.INDEXING,
            parser_name=parsed.parser_name,
            block_count=len(parsed.blocks),
            page_count=parsed.page_count,
        )
        chunks = chunk_blocks(document_id, parsed.blocks)
        store.save_chunks(document_id, chunks)
        vectors = embedding_provider.embed_passages([chunk.content for chunk in chunks])
        store.save_embeddings(
            DocumentEmbeddings(
                document_id=document_id,
                content_sha256=document.sha256,
                model_name=embedding_provider.model_name,
                dimension=len(vectors[0]) if vectors else 0,
                chunk_ids=[chunk.id for chunk in chunks],
                vectors=vectors,
            )
        )
        store.update_processing(
            document_id,
            DocumentStatus.READY,
            parser_name=parsed.parser_name,
            block_count=len(parsed.blocks),
            chunk_count=len(chunks),
            page_count=parsed.page_count,
        )
    except Exception as error:
        store.update_processing(
            document_id,
            DocumentStatus.FAILED,
            failure_reason=str(error)[:1000],
        )
        raise
