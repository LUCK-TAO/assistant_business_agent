"""Install the synthetic Xingyun Technology enterprise corpus into data/."""

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from uuid import NAMESPACE_URL, uuid5

from app.chunking import chunk_text
from app.embeddings import FastEmbedProvider
from app.models import Document, DocumentEmbeddings, DocumentStatus
from app.storage import LocalDocumentStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_PATH = PROJECT_ROOT / "datasets" / "enterprise_demo" / "corpus.json"
BACKUP_ROOT = PROJECT_ROOT / ".trash"
ACTIVE_STORE_ITEMS = ("uploads", "chunks", "embeddings", "documents.json")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm replacement of the active local knowledge base",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="let the API create vectors lazily on the first query",
    )
    return parser.parse_args()


def _load_documents() -> list[tuple[Document, bytes, list]]:
    dataset = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    prepared = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    created_at = datetime.now(UTC)

    for item in dataset["documents"]:
        semantic_id = item["id"]
        if semantic_id in seen_ids:
            raise RuntimeError(f"Duplicate enterprise document id: {semantic_id}")
        seen_ids.add(semantic_id)
        content = item["content"].encode("utf-8")
        fingerprint = sha256(content).hexdigest()
        if fingerprint in seen_hashes:
            raise RuntimeError(f"Duplicate enterprise document content: {semantic_id}")
        seen_hashes.add(fingerprint)

        document_id = uuid5(NAMESPACE_URL, f"enterprise-demo:{semantic_id}")
        chunks = chunk_text(document_id, item["content"])
        document = Document(
            id=document_id,
            filename=item["filename"],
            title=item["title"],
            content_type="text/plain",
            size_bytes=len(content),
            sha256=fingerprint,
            status=DocumentStatus.READY,
            chunk_count=len(chunks),
            created_at=created_at,
            source_type=item["source_type"],
            department=item["department"],
            allowed_users=item.get("allowed_users", []),
            allowed_departments=item.get("allowed_departments", []),
            classification=item["classification"],
            version=item.get("version", 1),
            effective_date=item.get("effective_date"),
            is_current=item.get("is_current", True),
        )
        prepared.append((document, content, chunks))
    return prepared


def _backup_active_store() -> Path | None:
    data_dir = DATA_DIR.resolve()
    expected = (PROJECT_ROOT / "data").resolve()
    if data_dir != expected or PROJECT_ROOT.resolve() not in data_dir.parents:
        raise RuntimeError("Refusing to modify a data directory outside this project.")

    existing = [data_dir / name for name in ACTIVE_STORE_ITEMS if (data_dir / name).exists()]
    if not existing:
        return None

    backup_dir = BACKUP_ROOT / f"active-knowledge-{datetime.now():%Y%m%d-%H%M%S}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for target in existing:
        resolved = target.resolve()
        if resolved.parent != data_dir:
            raise RuntimeError(f"Unsafe active-store path: {resolved}")
        shutil.move(str(resolved), str(backup_dir / target.name))
    return backup_dir


def main() -> None:
    args = _arguments()
    if not args.yes:
        raise SystemExit(
            "This replaces the active documents, chunks and vectors. "
            "Run again with --yes after confirming."
        )
    if not CORPUS_PATH.exists():
        raise RuntimeError(f"Enterprise corpus not found: {CORPUS_PATH}")

    prepared = _load_documents()
    backup_dir = _backup_active_store()
    store = LocalDocumentStore(DATA_DIR)
    provider = None if args.skip_embeddings else FastEmbedProvider(DATA_DIR / "model_cache")

    for document, content, chunks in prepared:
        store.save(document, content, chunks)
        if provider is not None:
            vectors = provider.embed_passages([chunk.content for chunk in chunks])
            store.save_embeddings(
                DocumentEmbeddings(
                    document_id=document.id,
                    content_sha256=document.sha256,
                    model_name=provider.model_name,
                    dimension=len(vectors[0]) if vectors else 0,
                    chunk_ids=[chunk.id for chunk in chunks],
                    vectors=vectors,
                )
            )

    chunk_count = sum(len(chunks) for _, _, chunks in prepared)
    print(f"Installed {len(prepared)} enterprise documents and {chunk_count} chunks.")
    print(f"Vectors: {'lazy' if provider is None else 'prebuilt'}")
    if backup_dir:
        print(f"Previous active knowledge base moved to: {backup_dir}")
    print("Preserved assistant.db, model_cache, evaluation_cache, and offline datasets.")


if __name__ == "__main__":
    main()
