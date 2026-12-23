"""Run a tiny real-model comparison of keyword, vector, and hybrid retrieval."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from app.embeddings import FastEmbedProvider
from app.main import app
from app.storage import LocalDocumentStore


DOCUMENTS = {
    "travel.txt": "一线城市住宿费用上限为每晚600元，报销时需要提供住宿发票。",
    "leave.txt": "员工请假需要提前提交申请，并获得直属领导批准。",
    "security.txt": "登录密码连续输错五次后，账户会被临时锁定。",
}

CASES = [
    ("出差住酒店最多能报多少钱？", "travel.txt"),
    ("员工如何申请休假？", "leave.txt"),
    ("密码错误多次会发生什么？", "security.txt"),
]


def main() -> None:
    previous_store = app.state.document_store
    previous_provider = app.state.embedding_provider

    with TemporaryDirectory() as temporary_directory:
        app.state.document_store = LocalDocumentStore(Path(temporary_directory))
        app.state.embedding_provider = FastEmbedProvider(Path("data/model_cache"))
        try:
            with TestClient(app) as client:
                for filename, text in DOCUMENTS.items():
                    response = client.post(
                        "/documents",
                        files={"file": (filename, text.encode(), "text/plain")},
                    )
                    response.raise_for_status()

                for mode in ("keyword", "vector", "hybrid"):
                    hits = 0
                    print(f"\n[{mode}]")
                    for question, expected_filename in CASES:
                        response = client.post(
                            "/query",
                            json={"query": question, "top_k": 1, "mode": mode},
                        )
                        response.raise_for_status()
                        results = response.json()["results"]
                        actual_filename = results[0]["filename"] if results else "<no result>"
                        hit = actual_filename == expected_filename
                        hits += int(hit)
                        print(
                            f"{'PASS' if hit else 'MISS'} | {question} | "
                            f"expected={expected_filename} actual={actual_filename}"
                        )
                    print(f"Hit@1 = {hits}/{len(CASES)}")
        finally:
            app.state.document_store = previous_store
            app.state.embedding_provider = previous_provider


if __name__ == "__main__":
    main()
