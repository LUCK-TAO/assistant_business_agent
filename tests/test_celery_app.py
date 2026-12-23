from app.celery_app import celery_app


def test_worker_includes_document_task_module() -> None:
    assert "app.tasks" in celery_app.conf.include
