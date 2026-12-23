"""Liveness and dependency-aware readiness checks."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
import os
from pathlib import Path
from time import perf_counter
from typing import Protocol

from app.auth import AuthStore
from app.models import HealthComponentResponse, ReadinessResponse
from app.object_storage import ObjectStore


class ReadinessChecker(Protocol):
    def check(self) -> ReadinessResponse: ...


class SystemReadinessChecker:
    """Check every dependency required by the complete RAG request path."""

    def __init__(
        self,
        *,
        auth_store: AuthStore,
        object_store: ObjectStore,
        redis_url: str,
        celery_app,
        model_cache_dir: Path,
    ) -> None:
        self.auth_store = auth_store
        self.object_store = object_store
        self.redis_url = redis_url
        self.celery_app = celery_app
        self.model_cache_dir = model_cache_dir

    def check(self) -> ReadinessResponse:
        checks: dict[str, tuple[Callable[[], None], str]] = {
            "postgresql": (
                self.auth_store.healthcheck,
                "PostgreSQL 可以正常读写",
            ),
            "redis": (self._check_redis, "Redis 可以正常响应"),
            "minio": (self.object_store.healthcheck, "MinIO 可以正常访问"),
            "celery": (self._check_celery, "Celery worker 可以正常响应"),
            "model_cache": (self._check_model_cache, "模型缓存目录可用"),
        }
        components = {
            name: self._run_check(check, success_detail)
            for name, (check, success_detail) in checks.items()
        }
        overall = (
            "ready"
            if all(component.status == "ok" for component in components.values())
            else "not_ready"
        )
        return ReadinessResponse(
            status=overall,
            checked_at=datetime.now(UTC),
            components=components,
        )

    @staticmethod
    def _run_check(
        check: Callable[[], None], success_detail: str
    ) -> HealthComponentResponse:
        started = perf_counter()
        try:
            check()
        except Exception as error:  # dependency SDKs expose different errors
            latency_ms = round((perf_counter() - started) * 1000, 2)
            return HealthComponentResponse(
                status="unavailable",
                latency_ms=latency_ms,
                detail=_safe_error_detail(error),
            )
        latency_ms = round((perf_counter() - started) * 1000, 2)
        return HealthComponentResponse(
            status="ok", latency_ms=latency_ms, detail=success_detail
        )

    def _check_redis(self) -> None:
        from redis import Redis

        client = Redis.from_url(
            self.redis_url,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        try:
            if client.ping() is not True:
                raise RuntimeError("Redis 未返回 PONG")
        finally:
            client.close()

    def _check_celery(self) -> None:
        replies = self.celery_app.control.inspect(timeout=1.0).ping()
        if not replies:
            raise RuntimeError("没有检测到可用的 Celery worker")

    def _check_model_cache(self) -> None:
        path = self.model_cache_dir
        if not path.exists():
            raise RuntimeError("模型缓存目录不存在")
        if not path.is_dir():
            raise RuntimeError("模型缓存路径不是目录")
        if not os.access(path, os.R_OK | os.W_OK):
            raise RuntimeError("模型缓存目录不可读写")


def _safe_error_detail(error: Exception) -> str:
    """Return a stable message without leaking endpoints, secrets, or traces."""

    if isinstance(error, RuntimeError) and str(error):
        return str(error)[:160]
    return f"{type(error).__name__}：依赖当前不可用"
