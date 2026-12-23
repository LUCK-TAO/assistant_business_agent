"""Celery application configured with Redis as broker and result backend."""

import os
from pathlib import Path

from celery import Celery

from app.config import load_env_file


load_env_file(Path(__file__).resolve().parents[1] / ".env")
redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
celery_app = Celery(
    "enterprise_knowledge_assistant",
    broker=redis_url,
    backend=redis_url,
    include=["app.tasks"],
)
celery_app.conf.update(
    task_track_started=True,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)
