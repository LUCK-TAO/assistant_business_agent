"""Run repeatable enterprise retrieval, answer, citation and ACL evaluation."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from fastapi.testclient import TestClient

from app.context_assembly import estimate_tokens
from app.evaluation import EvaluationCase, EvaluationObservation, calculate_qa_metrics
from app.llm import SYSTEM_PROMPT
from app.main import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "enterprise_demo" / "qa_eval.jsonl"
CORPUS_PATH = PROJECT_ROOT / "datasets" / "enterprise_demo" / "corpus.json"
REPORT_DIR = PROJECT_ROOT / "data" / "evaluation_runs"
ACCEPTANCE = {
    "recall_at_5": 0.85,
    "citation_accuracy": 0.95,
    "no_answer_accuracy": 0.90,
    "acl_leak_count": 0,
    "latency_p95_ms": 8000.0,
    "average_evidence_count": 3.0,
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-llm", action="store_true", help="call DeepSeek; may incur cost")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--mode", choices=("keyword", "vector", "hybrid"), default="hybrid")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keyword-weight", type=float, default=0.5)
    parser.add_argument("--vector-weight", type=float, default=0.5)
    parser.add_argument("--rrf-k", type=int, default=10)
    parser.add_argument("--context-top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test only")
    parser.add_argument("--label", default="baseline")
    parser.add_argument(
        "--input-price-per-million", type=float,
        default=float(os.environ.get("DEEPSEEK_INPUT_PRICE_PER_MILLION", "0")),
    )
    parser.add_argument(
        "--output-price-per-million", type=float,
        default=float(os.environ.get("DEEPSEEK_OUTPUT_PRICE_PER_MILLION", "0")),
    )
    return parser.parse_args()


def _load_cases() -> list[EvaluationCase]:
    cases = [
        EvaluationCase.model_validate_json(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) < 100 or len({case.id for case in cases}) != len(cases):
        raise RuntimeError("Evaluation JSONL must contain at least 100 unique cases.")
    corpus = {
        item["id"]: item["content"]
        for item in json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["documents"]
    }
    for case in cases:
        unknown = set(case.correct_document_ids) - set(corpus)
        if unknown:
            raise RuntimeError(f"{case.id} references unknown documents: {sorted(unknown)}")
        joined = "\n".join(corpus[doc_id] for doc_id in case.correct_document_ids)
        missing = [snippet for snippet in case.correct_evidence if snippet not in joined]
        if missing:
            raise RuntimeError(f"{case.id} has evidence absent from its documents: {missing}")
    return cases


def _semantic_document_id(document_id: str) -> str:
    for item in json.loads(CORPUS_PATH.read_text(encoding="utf-8"))["documents"]:
        expected = str(uuid5(NAMESPACE_URL, f"enterprise-demo:{item['id']}"))
        if expected == document_id:
            return item["id"]
    return f"unknown:{document_id}"


def _observe(
    client: TestClient,
    case: EvaluationCase,
    arguments: argparse.Namespace,
) -> EvaluationObservation:
    payload = {
        "query": case.question,
        "top_k": 5,
        "mode": arguments.mode,
        "keyword_weight": arguments.keyword_weight,
        "vector_weight": arguments.vector_weight,
        "rrf_k": arguments.rrf_k,
        "rerank": arguments.rerank,
        "context_top_k": arguments.context_top_k,
        "max_contexts_per_document": 1,
        "answer_mode": "strict",
    }
    started = perf_counter()
    response = client.post("/answer" if arguments.with_llm else "/query", json=payload)
    latency_ms = (perf_counter() - started) * 1000
    if response.status_code != 200:
        raise RuntimeError(f"{case.id} failed with {response.status_code}: {response.text}")
    body = response.json()
    retrieval = body["retrieval"] if arguments.with_llm else body
    contexts = retrieval["contexts"]
    citation_to_document = {
        context["citation_id"]: _semantic_document_id(context["document_id"])
        for context in contexts
    }
    if arguments.with_llm:
        answer = body["answer"]
        predicted_abstain = body["insufficient_evidence"]
        citation_ids = [
            citation_id
            for claim in body["claims"]
            for citation_id in claim["citation_ids"]
        ]
    else:
        extracted = body.get("extractive_answer")
        answer = extracted["text"] if extracted else ""
        predicted_abstain = extracted is None
        citation_ids = extracted["citation_ids"] if extracted else []

    input_tokens = estimate_tokens(
        (SYSTEM_PROMPT if arguments.with_llm else "")
        + case.question
        + retrieval["context_text"]
    )
    output_tokens = estimate_tokens(answer)
    cost = 0.0 if not arguments.with_llm else None
    if arguments.with_llm and (
        arguments.input_price_per_million or arguments.output_price_per_million
    ):
        cost = (
            input_tokens * arguments.input_price_per_million
            + output_tokens * arguments.output_price_per_million
        ) / 1_000_000
    return EvaluationObservation(
        case_id=case.id,
        ranked_document_ids=[
            _semantic_document_id(result["document_id"])
            for result in retrieval["results"]
        ],
        context_document_ids=[
            _semantic_document_id(context["document_id"]) for context in contexts
        ],
        cited_document_ids=[citation_to_document.get(cid, f"unknown-citation:{cid}") for cid in citation_ids],
        answer=answer,
        predicted_abstain=predicted_abstain,
        latency_ms=round(latency_ms, 3),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost=cost,
    )


def _login(client: TestClient, role: str) -> None:
    username = os.environ.get("ADMIN_USERNAME" if role == "admin" else "USER_USERNAME", role)
    password = os.environ.get("ADMIN_PASSWORD" if role == "admin" else "USER_PASSWORD", role)
    response = client.post("/auth/login", json={"username": username, "password": password})
    if response.status_code != 200:
        raise RuntimeError(f"Cannot log in evaluation role {role}.")


def _acceptance(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checks = {}
    for name, target in ACCEPTANCE.items():
        value = metrics[name]
        passed = value <= target if name in {"acl_leak_count", "latency_p95_ms", "average_evidence_count"} else value >= target
        checks[name] = {"value": value, "target": target, "passed": passed}
    return checks


def main() -> None:
    args = _arguments()
    cases = _load_cases()
    if args.split != "all":
        cases = [case for case in cases if case.split == args.split]
    if args.limit is not None:
        cases = cases[: args.limit]
    observations: list[EvaluationObservation] = []
    with TestClient(app) as admin_client, TestClient(app) as user_client:
        clients = {"admin": admin_client, "user": user_client}
        for role, client in clients.items():
            _login(client, role)
        for index, case in enumerate(cases, 1):
            observations.append(_observe(clients[case.evaluation_role], case, args))
            if index % 10 == 0 or index == len(cases):
                print(f"Evaluated {index}/{len(cases)}")

    split_metrics = {
        split: calculate_qa_metrics(
            [case for case in cases if case.split == split], observations
        )
        for split in ("dev", "test")
        if any(case.split == split for case in cases)
    }
    acceptance_metrics = split_metrics.get("test") or calculate_qa_metrics(cases, observations)
    report = {
        "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ"),
        "created_at": datetime.now(UTC).isoformat(),
        "label": args.label,
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "dataset_sha256": sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "answer_backend": "deepseek" if args.with_llm else "local_extractive",
        "token_note": "estimated with the local tokenizer heuristic; configure per-million prices for cost",
        "configuration": {
            "mode": args.mode, "rerank": args.rerank,
            "keyword_weight": args.keyword_weight, "vector_weight": args.vector_weight,
            "rrf_k": args.rrf_k, "context_top_k": args.context_top_k,
            "input_price_per_million": args.input_price_per_million,
            "output_price_per_million": args.output_price_per_million,
        },
        "metrics": split_metrics,
        "acceptance": _acceptance(acceptance_metrics),
        "passed": all(item["passed"] for item in _acceptance(acceptance_metrics).values()),
        "cases": [
            {**case.model_dump(mode="json"), "observation": observation.model_dump(mode="json")}
            for case, observation in zip(cases, observations, strict=True)
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in args.label)
    report_path = REPORT_DIR / f"{report['run_id']}-{safe_label}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": split_metrics, "acceptance": report["acceptance"], "passed": report["passed"]}, ensure_ascii=False, indent=2))
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
