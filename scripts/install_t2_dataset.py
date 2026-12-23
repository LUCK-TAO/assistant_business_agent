"""Replace the main local documents with the already indexed T2 sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "public" / "t2_retrieval_sample.json"
MAIN_DATA_DIR = PROJECT_ROOT / "data"
EVALUATION_CACHE_VERSION = "v1"
STORE_DIRECTORIES = ("uploads", "chunks", "embeddings")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm replacement of documents in the main data directory",
    )
    return parser.parse_args()


def _source_directory() -> Path:
    if not DATASET_PATH.exists():
        raise RuntimeError("T2 sample is missing; run the download script first.")
    fingerprint = sha256(DATASET_PATH.read_bytes()).hexdigest()[:12]
    source = (
        MAIN_DATA_DIR
        / "evaluation_cache"
        / f"{EVALUATION_CACHE_VERSION}-{fingerprint}"
    ).resolve()
    if not (source / "documents.json").exists():
        raise RuntimeError(
            "T2 index is missing; run the evaluation script with --skip-reranker first."
        )
    return source


def main() -> None:
    arguments = _parse_arguments()
    if not arguments.yes:
        raise SystemExit(
            "This replaces the main uploads, chunks, embeddings, and documents.json. "
            "Run again with --yes after confirming."
        )

    destination = MAIN_DATA_DIR.resolve()
    expected_destination = (PROJECT_ROOT / "data").resolve()
    if destination != expected_destination or PROJECT_ROOT not in destination.parents:
        raise RuntimeError("Refusing to modify a data directory outside this project.")

    source = _source_directory()
    source_documents = json.loads(
        (source / "documents.json").read_text(encoding="utf-8")
    )

    for directory_name in STORE_DIRECTORIES:
        target = destination / directory_name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source / directory_name, target)

    metadata_target = destination / "documents.json"
    if metadata_target.exists():
        metadata_target.unlink()
    shutil.copy2(source / "documents.json", metadata_target)

    print(f"Installed {len(source_documents)} T2 documents into {destination}")
    print("Preserved model_cache and evaluation_cache")


if __name__ == "__main__":
    main()
