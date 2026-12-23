"""Run a real API -> MinIO -> Redis -> Celery -> parser smoke test.

The script uses the repository's normal PDF fixture, rewrites its harmless PDF
metadata to make every run unique, and deletes the uploaded test document when
the run finishes.
"""

from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx
from reportlab.pdfgen.canvas import Canvas

from app.config import load_env_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def unique_pdf_fixture() -> bytes:
    output = io.BytesIO()
    run_id = str(uuid4())
    canvas = Canvas(output)
    canvas.setTitle(f"End-to-end test {run_id}")
    canvas.drawString(72, 780, "End-to-end ingestion test")
    canvas.drawString(72, 750, "Travel allowance limit is 600 CNY.")
    canvas.drawString(72, 720, f"Run ID: {run_id}")
    canvas.showPage()
    canvas.save()
    return output.getvalue()


def run(base_url: str, timeout_seconds: int) -> None:
    load_env_file(PROJECT_ROOT / ".env")
    username = os.environ.get("ADMIN_USERNAME", "admin")
    password = os.environ.get("ADMIN_PASSWORD")
    if not password:
        raise RuntimeError(".env 中未配置 ADMIN_PASSWORD。")

    document_id: str | None = None
    terminal_status: str | None = None
    started_at = time.perf_counter()

    with httpx.Client(
        base_url=base_url,
        timeout=60.0,
        follow_redirects=False,
    ) as client:
        health = client.get("/health")
        health.raise_for_status()
        print(f"[OK] API health: {health.json()}")

        login = client.post(
            "/auth/login",
            json={"username": username, "password": password},
        )
        login.raise_for_status()
        print(f"[OK] Login: {login.json()['username']} ({login.json()['role']})")

        try:
            upload = client.post(
                "/documents",
                files={"file": ("e2e-normal.pdf", unique_pdf_fixture(), "application/pdf")},
                data={
                    "department": "e2e-test",
                    "classification": "internal",
                    "allowed_departments": "all",
                    "allowed_users": "",
                },
            )
            upload.raise_for_status()
            document = upload.json()
            document_id = document["id"]
            statuses = [document["status"]]
            print(f"[OK] Upload accepted: {document_id}, status={document['status']}")

            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                time.sleep(2)
                response = client.get(f"/documents/{document_id}")
                response.raise_for_status()
                current = response.json()
                if current["status"] != statuses[-1]:
                    statuses.append(current["status"])
                    print(f"[OK] Status changed: {current['status']}")
                if current["status"] in {"ready", "failed"}:
                    terminal_status = current["status"]
                    if terminal_status == "failed":
                        raise RuntimeError(
                            f"异步入库失败：{current.get('failure_reason') or '无失败原因'}"
                        )
                    break
            else:
                raise TimeoutError(
                    f"等待 {timeout_seconds} 秒后仍未完成，已观察状态：{statuses}"
                )

            blocks = client.get(f"/documents/{document_id}/blocks")
            blocks.raise_for_status()
            chunks = client.get(f"/documents/{document_id}/chunks")
            chunks.raise_for_status()
            source = client.get(f"/documents/{document_id}/source")
            if source.status_code not in {302, 307}:
                source.raise_for_status()

            elapsed = time.perf_counter() - started_at
            print(f"[OK] Blocks: {len(blocks.json())}")
            print(f"[OK] Chunks: {len(chunks.json())}")
            print(f"[OK] Source redirect: HTTP {source.status_code}")
            print(f"[PASS] End-to-end ingestion completed in {elapsed:.1f}s")
        finally:
            if document_id:
                cleanup = client.delete(f"/documents/{document_id}")
                if cleanup.is_success:
                    print(f"[OK] Test document cleaned up: {document_id}")
                else:
                    print(
                        f"[WARN] Cleanup failed: HTTP {cleanup.status_code} "
                        f"{cleanup.text[:300]}"
                    )

    if terminal_status != "ready":
        raise RuntimeError("端到端测试未达到 ready 状态。")


def main() -> None:
    parser = argparse.ArgumentParser(description="企业知识助手端到端冒烟测试")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    run(args.base_url, args.timeout)


if __name__ == "__main__":
    main()
