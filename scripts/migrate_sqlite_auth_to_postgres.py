"""One-time, idempotent migration of users and active sessions to PostgreSQL."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path
import sqlite3
import sys

import psycopg
from psycopg.rows import dict_row

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.auth import AuthStore
from app.config import load_env_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "assistant.db",
    )
    args = parser.parse_args()
    load_env_file(PROJECT_ROOT / ".env")
    source_path = args.sqlite_path.resolve()
    if not source_path.is_file():
        raise SystemExit(f"SQLite source does not exist: {source_path}")

    store = AuthStore(
        os.environ["DATABASE_URL"],
        admin_username=os.environ["ADMIN_USERNAME"],
        admin_password=os.environ["ADMIN_PASSWORD"],
        user_username=os.environ["USER_USERNAME"],
        user_password=os.environ["USER_PASSWORD"],
        admin_department=os.environ.get("ADMIN_DEPARTMENT", "executive"),
        user_department=os.environ.get("USER_DEPARTMENT", "rd"),
    )
    users, sessions = _read_source(source_path)
    migrated_sessions = _write_target(store.database_url, users, sessions)
    print(
        f"迁移完成：{len(users)} 个账号，{migrated_sessions} 个仍有效的登录会话。"
    )
    print(f"旧数据库已保留：{source_path}")


def _read_source(path: Path) -> tuple[list[sqlite3.Row], list[sqlite3.Row]]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        users = connection.execute(
            """SELECT id, username, password_hash, role, department, active,
                      system_account, created_at FROM users"""
        ).fetchall()
        sessions = connection.execute(
            """SELECT sessions.token_hash, sessions.expires_at, users.username
               FROM sessions JOIN users ON users.id = sessions.user_id"""
        ).fetchall()
        return users, sessions
    finally:
        connection.close()


def _write_target(
    database_url: str,
    users: list[sqlite3.Row],
    sessions: list[sqlite3.Row],
) -> int:
    migrated_sessions = 0
    now = datetime.now(UTC)
    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        for user in users:
            connection.execute(
                """INSERT INTO users (
                       username, password_hash, role, department, active,
                       system_account, created_at
                   ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT(username) DO UPDATE SET
                       password_hash = excluded.password_hash,
                       role = excluded.role,
                       department = excluded.department,
                       active = excluded.active,
                       system_account = excluded.system_account""",
                (
                    user["username"],
                    user["password_hash"],
                    user["role"],
                    user["department"],
                    bool(user["active"]),
                    bool(user["system_account"]),
                    _parse_datetime(user["created_at"]),
                ),
            )
        for session in sessions:
            expires_at = _parse_datetime(session["expires_at"])
            if expires_at <= now:
                continue
            target_user = connection.execute(
                "SELECT id FROM users WHERE username = %s",
                (session["username"],),
            ).fetchone()
            if target_user is None:
                continue
            connection.execute(
                """INSERT INTO sessions (token_hash, user_id, expires_at)
                   VALUES (%s, %s, %s)
                   ON CONFLICT(token_hash) DO UPDATE SET
                       user_id = excluded.user_id,
                       expires_at = excluded.expires_at""",
                (session["token_hash"], target_user["id"], expires_at),
            )
            migrated_sessions += 1
    return migrated_sessions


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


if __name__ == "__main__":
    main()
