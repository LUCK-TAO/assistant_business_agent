"""Tune hybrid retrieval on development data and evaluate on held-out T2 data."""

import argparse
from hashlib import sha256
import html
import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.embeddings import FastEmbedProvider
from app.hybrid_retrieval import reciprocal_rank_fusion
from app.main import app
from app.models import SearchResult
from app.reranking import FastEmbedReranker, rerank_results
from app.storage import LocalDocumentStore


DATASET_PATH = Path("datasets/public/t2_retrieval_sample.json")
REPORT_PATH = Path("datasets/public/t2_retrieval_evaluation.json")
RETRIEVAL_CANDIDATE_COUNT = 50
RERANK_CANDIDATE_COUNT = 20
METRIC_CUTOFFS = (1, 5, 10, 20)
VECTOR_WEIGHTS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
RRF_K_VALUES = (10, 20, 30, 60)
EVALUATION_CACHE_VERSION = "v1"
HTML_MARKER_PATTERN = re.compile(r"<(?:br\s*/?|img(?:\s[^>]*)?)>", re.IGNORECASE)


def _clean_document_text(text: str) -> str:
    """Turn the dataset's simple HTML markers into readable plain text."""

    text = HTML_MARKER_PATTERN.sub("\n", html.unescape(text))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def calculate_metrics(
    ranked_document_ids: list[list[str]],
    relevant_document_ids: list[set[str]],
    cutoffs: tuple[int, ...] = METRIC_CUTOFFS,
) -> dict[str, float | int]:
    """Calculate document-level Hit@K plus MRR@5."""

    if len(ranked_document_ids) != len(relevant_document_ids):
        raise ValueError("rankings and relevance labels must have the same length")
    if not cutoffs or any(cutoff < 1 for cutoff in cutoffs):
        raise ValueError("metric cutoffs must be positive")

    first_relevant_ranks: list[int | None] = []
    for ranking, relevant_ids in zip(
        ranked_document_ids,
        relevant_document_ids,
        strict=True,
    ):
        first_relevant_ranks.append(
            next(
                (
                    rank
                    for rank, document_id in enumerate(ranking, start=1)
                    if document_id in relevant_ids
                ),
                None,
            )
        )

    query_count = len(ranked_document_ids)
    denominator = query_count or 1
    metrics: dict[str, float | int] = {"query_count": query_count}
    for cutoff in cutoffs:
        hits = sum(
            rank is not None and rank <= cutoff for rank in first_relevant_ranks
        )
        metrics[f"hit_at_{cutoff}"] = hits
        metrics[f"hit_at_{cutoff}_rate"] = round(hits / denominator, 4)

    reciprocal_rank_total = sum(
        1.0 / rank
        for rank in first_relevant_ranks
        if rank is not None and rank <= 5
    )
    metrics["mrr_at_5"] = round(reciprocal_rank_total / denominator, 4)
    return metrics


def _document_ranking(
    results: list[SearchResult],
    corpus_id_by_document_id: dict[str, str],
) -> list[str]:
    """Collapse chunk results into a unique document ranking."""

    ranking: list[str] = []
    seen: set[str] = set()
    for result in results:
        corpus_id = corpus_id_by_document_id[str(result.document_id)]
        if corpus_id not in seen:
            seen.add(corpus_id)
            ranking.append(corpus_id)
    return ranking


def _metrics_for_queries(
    queries: list[dict[str, Any]],
    rankings_by_query_id: dict[str, list[str]],
) -> dict[str, float | int]:
    return calculate_metrics(
        [rankings_by_query_id[query["id"]] for query in queries],
        [set(query["relevant_document_ids"]) for query in queries],
    )


def _query_details(
    queries: list[dict[str, Any]],
    rankings_by_query_id: dict[str, list[str]],
) -> list[dict[str, Any]]:
    details = []
    for query in queries:
        ranking = rankings_by_query_id[query["id"]]
        relevant = set(query["relevant_document_ids"])
        first_rank = next(
            (
                rank
                for rank, document_id in enumerate(ranking, start=1)
                if document_id in relevant
            ),
            None,
        )
        details.append(
            {
                "query_id": query["id"],
                "query": query["text"],
                "relevant_document_ids": query["relevant_document_ids"],
                "first_relevant_rank": first_rank,
                "top_document_ids": ranking[: max(METRIC_CUTOFFS)],
            }
        )
    return details


def _print_metrics(label: str, metrics: dict[str, float | int]) -> None:
    print(
        f"{label}: Hit@1={metrics['hit_at_1_rate']:.1%}, "
        f"Hit@5={metrics['hit_at_5_rate']:.1%}, "
        f"Hit@10={metrics['hit_at_10_rate']:.1%}, "
        f"Hit@20={metrics['hit_at_20_rate']:.1%}, "
        f"MRR@5={metrics['mrr_at_5']:.4f}"
    )


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="run retrieval tuning without downloading/running the reranker",
    )
    return parser.parse_args()


def main() -> None:
    arguments = _parse_arguments()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    queries = dataset["queries"]
    development_queries = [
        query for query in queries if query["split"] == "development"
    ]
    test_queries = [query for query in queries if query["split"] == "test"]
    corpus = dataset["corpus"]
    previous_store = app.state.document_store
    previous_provider = app.state.embedding_provider
    dataset_fingerprint = sha256(DATASET_PATH.read_bytes()).hexdigest()[:12]
    evaluation_directory = (
        Path("data/evaluation_cache")
        / f"{EVALUATION_CACHE_VERSION}-{dataset_fingerprint}"
    )

    app.state.document_store = LocalDocumentStore(evaluation_directory)
    app.state.embedding_provider = FastEmbedProvider(Path("data/model_cache"))
    try:
        with TestClient(app) as client:
                corpus_id_by_document_id: dict[str, str] = {}
                existing_by_filename = {
                    document.filename: document
                    for document in app.state.document_store.list_all()
                }
                print(f"正在导入 {len(corpus)} 篇评测文档……")
                for index, document in enumerate(corpus, start=1):
                    filename = f"t2_{document['id']}.txt"
                    existing = existing_by_filename.get(filename)
                    if existing is None:
                        response = client.post(
                            "/documents",
                            files={
                                "file": (
                                    filename,
                                    _clean_document_text(document["text"]).encode(
                                        "utf-8"
                                    ),
                                    "text/plain",
                                )
                            },
                        )
                        response.raise_for_status()
                        document_id = response.json()["id"]
                    else:
                        document_id = str(existing.id)
                    corpus_id_by_document_id[document_id] = document["id"]
                    if index % 50 == 0 or index == len(corpus):
                        print(f"  已导入 {index}/{len(corpus)}")

                retrieval_cache_path = evaluation_directory / "retrieval_candidates.json"
                raw_results: dict[str, dict[str, list[SearchResult]]] = {}
                if retrieval_cache_path.exists():
                    cached_results = json.loads(
                        retrieval_cache_path.read_text(encoding="utf-8")
                    )
                    raw_results = {
                        query_id: {
                            mode: [SearchResult.model_validate(item) for item in items]
                            for mode, items in modes.items()
                        }
                        for query_id, modes in cached_results.items()
                    }
                    print("  已复用本地检索候选缓存")
                else:
                    for index, query in enumerate(queries, start=1):
                        raw_results[query["id"]] = {}
                        for mode in ("keyword", "vector"):
                            response = client.post(
                                "/query",
                                json={
                                    "query": query["text"],
                                    "top_k": RETRIEVAL_CANDIDATE_COUNT,
                                    "mode": mode,
                                },
                            )
                            response.raise_for_status()
                            raw_results[query["id"]][mode] = [
                                SearchResult.model_validate(item)
                                for item in response.json()["results"]
                            ]
                        if index % 10 == 0 or index == len(queries):
                            print(f"  已检索 {index}/{len(queries)} 个问题")
                    retrieval_cache_path.write_text(
                        json.dumps(
                            {
                                query_id: {
                                    mode: [
                                        item.model_dump(mode="json") for item in items
                                    ]
                                    for mode, items in modes.items()
                                }
                                for query_id, modes in raw_results.items()
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

                report: dict[str, Any] = {
                    "dataset": str(DATASET_PATH),
                    "document_count": len(corpus),
                    "query_count": len(queries),
                    "development_query_count": len(development_queries),
                    "test_query_count": len(test_queries),
                    "metric_cutoffs": list(METRIC_CUTOFFS),
                    "baselines": {},
                    "hybrid_tuning": {},
                }

                for mode in ("keyword", "vector"):
                    rankings = {
                        query["id"]: _document_ranking(
                            raw_results[query["id"]][mode],
                            corpus_id_by_document_id,
                        )
                        for query in queries
                    }
                    report["baselines"][mode] = {
                        "development": _metrics_for_queries(
                            development_queries,
                            rankings,
                        ),
                        "test": _metrics_for_queries(test_queries, rankings),
                    }
                    _print_metrics(
                        f"{mode} 测试集",
                        report["baselines"][mode]["test"],
                    )

                grid_results = []
                best_configuration: dict[str, Any] | None = None
                for vector_weight in VECTOR_WEIGHTS:
                    keyword_weight = round(1.0 - vector_weight, 1)
                    for rrf_k in RRF_K_VALUES:
                        rankings = {}
                        for query in development_queries:
                            fused = reciprocal_rank_fusion(
                                raw_results[query["id"]]["keyword"],
                                raw_results[query["id"]]["vector"],
                                RETRIEVAL_CANDIDATE_COUNT,
                                rrf_k=rrf_k,
                                keyword_weight=keyword_weight,
                                vector_weight=vector_weight,
                            )
                            rankings[query["id"]] = _document_ranking(
                                fused,
                                corpus_id_by_document_id,
                            )
                        metrics = _metrics_for_queries(development_queries, rankings)
                        configuration = {
                            "keyword_weight": keyword_weight,
                            "vector_weight": vector_weight,
                            "rrf_k": rrf_k,
                            "development_metrics": metrics,
                        }
                        grid_results.append(configuration)
                        selection_key = (
                            metrics["mrr_at_5"],
                            metrics["hit_at_5_rate"],
                            metrics["hit_at_20_rate"],
                            -rrf_k,
                        )
                        if best_configuration is None or selection_key > tuple(
                            best_configuration["selection_key"]
                        ):
                            best_configuration = {
                                **configuration,
                                "selection_key": list(selection_key),
                            }

                assert best_configuration is not None
                keyword_weight = best_configuration["keyword_weight"]
                vector_weight = best_configuration["vector_weight"]
                rrf_k = best_configuration["rrf_k"]
                print(
                    "开发集选中参数："
                    f"keyword={keyword_weight}, vector={vector_weight}, k={rrf_k}"
                )

                test_fused_chunks: dict[str, list[SearchResult]] = {}
                test_hybrid_rankings: dict[str, list[str]] = {}
                for query in test_queries:
                    fused = reciprocal_rank_fusion(
                        raw_results[query["id"]]["keyword"],
                        raw_results[query["id"]]["vector"],
                        RETRIEVAL_CANDIDATE_COUNT,
                        rrf_k=rrf_k,
                        keyword_weight=keyword_weight,
                        vector_weight=vector_weight,
                    )
                    test_fused_chunks[query["id"]] = fused
                    test_hybrid_rankings[query["id"]] = _document_ranking(
                        fused,
                        corpus_id_by_document_id,
                    )

                test_hybrid_metrics = _metrics_for_queries(
                    test_queries,
                    test_hybrid_rankings,
                )
                _print_metrics("weighted_hybrid 测试集", test_hybrid_metrics)
                report["hybrid_tuning"] = {
                    "selection_metric": "development MRR@5, then Hit@5 and Hit@20",
                    "grid": grid_results,
                    "selected": {
                        key: best_configuration[key]
                        for key in ("keyword_weight", "vector_weight", "rrf_k")
                    },
                    "development_metrics": best_configuration[
                        "development_metrics"
                    ],
                    "test_metrics": test_hybrid_metrics,
                    "test_queries": _query_details(
                        test_queries,
                        test_hybrid_rankings,
                    ),
                }

                if not arguments.skip_reranker:
                    print("正在使用交叉编码器重排测试集 Top 20……")
                    reranker = FastEmbedReranker(Path("data/model_cache"))
                    reranked_rankings: dict[str, list[str]] = {}
                    for index, query in enumerate(test_queries, start=1):
                        reranked = rerank_results(
                            query["text"],
                            test_fused_chunks[query["id"]][
                                :RERANK_CANDIDATE_COUNT
                            ],
                            reranker,
                            RERANK_CANDIDATE_COUNT,
                        )
                        reranked_rankings[query["id"]] = _document_ranking(
                            reranked,
                            corpus_id_by_document_id,
                        )
                        if index % 10 == 0 or index == len(test_queries):
                            print(f"  已重排 {index}/{len(test_queries)}")
                    reranked_metrics = _metrics_for_queries(
                        test_queries,
                        reranked_rankings,
                    )
                    _print_metrics("reranked_hybrid 测试集", reranked_metrics)
                    report["reranking"] = {
                        "model": reranker.model_name,
                        "candidate_count": RERANK_CANDIDATE_COUNT,
                        "test_metrics": reranked_metrics,
                        "test_queries": _query_details(
                            test_queries,
                            reranked_rankings,
                        ),
                    }
                else:
                    report["reranking"] = {"skipped": True}

                REPORT_PATH.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"详细报告已保存到：{REPORT_PATH.resolve()}")
    finally:
        app.state.document_store = previous_store
        app.state.embedding_provider = previous_provider


if __name__ == "__main__":
    main()
