"""Download a reproducible T2Retrieval evaluation sample."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


API_ROOT = "https://datasets-server.huggingface.co"
DATASET = "mteb/T2Retrieval"
OUTPUT_PATH = Path("datasets/public/t2_retrieval_sample.json")
CACHE_DIR = Path("datasets/.cache/t2_retrieval")
PARQUET_PATHS = {
    "default": "data/dev-00000-of-00001.parquet",
    "queries": "queries/dev-00000-of-00001.parquet",
    "corpus": "corpus/dev-00000-of-00001.parquet",
}
QUERY_COUNT = 120
TARGET_DOCUMENT_COUNT = 500
SOURCE_ROW_COUNT = 2000
REQUEST_DELAY_SECONDS = 0.15
SPLIT_SEED = 20260901
TIMEOUT_SECONDS = 60

SESSION = requests.Session()
SESSION.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=3,
            connect=3,
            read=3,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
    ),
)


def _get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    response = SESSION.get(
        f"{API_ROOT}/{path}",
        params=params,
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def _rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    while len(rows) < length:
        batch_length = min(100, length - len(rows))
        batch_offset = offset + len(rows)
        cache_path = CACHE_DIR / f"{config}-{split}-{batch_offset}-{batch_length}.json"
        if cache_path.exists():
            batch = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            payload = _get(
                "rows",
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": batch_offset,
                    "length": batch_length,
                },
            )
            batch = [item["row"] for item in payload["rows"]]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(batch, ensure_ascii=False),
                encoding="utf-8",
            )
            time.sleep(REQUEST_DELAY_SECONDS)
        rows.extend(batch)
        if len(batch) < batch_length:
            break
    return rows


def _parquet_rows(config: str, length: int) -> list[dict[str, Any]]:
    """Read a prefix from the upstream Parquet file without the viewer API."""

    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(
            "Parquet mode requires pyarrow. Install it or use --source api."
        ) from error

    relative_path = PARQUET_PATHS[config]
    local_path = CACHE_DIR / relative_path.replace("/", "-")
    if not local_path.exists():
        local_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/{relative_path}"
        with SESSION.get(url, stream=True, timeout=TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            with local_path.open("wb") as output:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if block:
                        output.write(block)

    batches = parquet.ParquetFile(local_path).iter_batches(batch_size=length)
    try:
        return next(batches).to_pylist()
    except StopIteration:
        return []


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("api", "parquet"),
        default="api",
        help="viewer API is smaller; parquet is larger but avoids API rate limits",
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()

    def load_rows(config: str, length: int) -> list[dict[str, Any]]:
        if arguments.source == "parquet":
            return _parquet_rows(config, length)
        return _rows(DATASET, config, "dev", 0, length)

    qrels = load_rows("default", SOURCE_ROW_COUNT)
    query_ids: list[str] = []
    for item in qrels:
        query_id = item["query-id"]
        if query_id not in query_ids:
            query_ids.append(query_id)
        if len(query_ids) == QUERY_COUNT:
            break
    if len(query_ids) < QUERY_COUNT:
        raise RuntimeError("Not enough qrels were returned to build the sample")

    relevant_ids_by_query = {query_id: [] for query_id in query_ids}
    for item in qrels:
        query_id = item["query-id"]
        corpus_id = item["corpus-id"]
        if (
            query_id in relevant_ids_by_query
            and corpus_id not in relevant_ids_by_query[query_id]
        ):
            relevant_ids_by_query[query_id].append(corpus_id)

    query_rows = load_rows("queries", max(map(int, query_ids)) + 1)
    query_by_id = {item["_id"]: item["text"] for item in query_rows}

    positive_ids = list(
        dict.fromkeys(
            document_id
            for query_id in query_ids
            for document_id in relevant_ids_by_query[query_id]
        )
    )
    corpus_rows = load_rows("corpus", SOURCE_ROW_COUNT)
    corpus_candidates = {
        item["_id"]: {"id": item["_id"], "text": item["text"]}
        for item in corpus_rows
    }
    missing_ids = sorted(set(positive_ids) - set(corpus_candidates))
    if missing_ids:
        raise RuntimeError(
            "Positive documents were not found in the source window: "
            f"{missing_ids}. Increase SOURCE_ROW_COUNT."
        )
    corpus_by_id = {
        document_id: corpus_candidates[document_id]
        for document_id in positive_ids
    }

    negative_count = max(0, TARGET_DOCUMENT_COUNT - len(corpus_by_id))
    negatives = [
        item for item in corpus_candidates.values() if item["id"] not in corpus_by_id
    ][:negative_count]
    for item in negatives:
        corpus_by_id[item["id"]] = item

    shuffled_query_ids = query_ids.copy()
    random.Random(SPLIT_SEED).shuffle(shuffled_query_ids)
    development_ids = set(shuffled_query_ids[: QUERY_COUNT // 2])

    output = {
        "metadata": {
            "source_dataset": DATASET,
            "source_url": "https://huggingface.co/datasets/mteb/T2Retrieval",
            "license": "apache-2.0",
            "sampling": (
                f"first {QUERY_COUNT} qids with all relevance labels available "
                f"in the first {SOURCE_ROW_COUNT} qrels; corpus padded to at least "
                f"{TARGET_DOCUMENT_COUNT} documents"
            ),
            "split_seed": SPLIT_SEED,
            "development_query_count": len(development_ids),
            "test_query_count": QUERY_COUNT - len(development_ids),
            "purpose": "Small learning and retrieval-pipeline validation sample",
        },
        "queries": [
            {
                "id": query_id,
                "text": query_by_id[query_id],
                "relevant_document_ids": relevant_ids_by_query[query_id],
                "split": "development" if query_id in development_ids else "test",
            }
            for query_id in query_ids
        ],
        "corpus": list(corpus_by_id.values()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(output['queries'])} queries and {len(output['corpus'])} documents")
    print(OUTPUT_PATH.resolve())


if __name__ == "__main__":
    main()
