"""PostgreSQL-backed authentication and role-based authorization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import pbkdf2_hmac, sha256
import hmac
import secrets
from collections.abc import Mapping
from typing import Any

import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row


PASSWORD_ITERATIONS = 600_000
SESSION_HOURS = 12


@dataclass(frozen=True)
class AuthUser:
    id: int
    username: str
    role: str
    department: str
    active: bool = True


@dataclass(frozen=True)
class ManagedUser:
    id: int
    username: str
    role: str
    department: str
    active: bool
    system_account: bool
    created_at: str


class DuplicateUsernameError(ValueError):
    pass


class UserNotFoundError(LookupError):
    pass


class AuthStore:
    """Persist users and hashed login sessions in PostgreSQL."""

    def __init__(
        self,
        database_url: str,
        *,
        admin_username: str,
        admin_password: str,
        user_username: str,
        user_password: str,
        admin_department: str = "executive",
        user_department: str = "rd",
    ) -> None:
        if not database_url.strip():
            raise ValueError("DATABASE_URL cannot be empty")
        self.database_url = database_url
        self._initialize()
        self._upsert_configured_user(
            admin_username, admin_password, "admin", admin_department
        )
        self._upsert_configured_user(
            user_username, user_password, "user", user_department
        )

    def authenticate(self, username: str, password: str) -> AuthUser | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT id, username, role, department, active, password_hash
                   FROM users WHERE username = %s AND active = TRUE""",
                (username.strip(),),
            ).fetchone()
        if row is None or not _verify_password(password, row["password_hash"]):
            return None
        return AuthUser(
            id=row["id"], username=row["username"], role=row["role"],
            department=row["department"], active=bool(row["active"]),
        )

    def healthcheck(self) -> None:
        """Raise when PostgreSQL cannot serve a minimal query."""

        with self._connect() as connection:
            row = connection.execute("SELECT 1 AS healthy").fetchone()
        if row is None or row["healthy"] != 1:
            raise RuntimeError("PostgreSQL 健康查询未返回预期结果")

    def create_session(self, user_id: int) -> str:
        raw_token = secrets.token_urlsafe(32)
        expires_at = datetime.now(UTC) + timedelta(hours=SESSION_HOURS)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                (_token_hash(raw_token), user_id, expires_at),
            )
        return raw_token

    def user_for_session(self, raw_token: str | None) -> AuthUser | None:
        if not raw_token:
            return None
        now = datetime.now(UTC)
        with self._connect() as connection:
            connection.execute("DELETE FROM sessions WHERE expires_at <= %s", (now,))
            row = connection.execute(
                """
                SELECT users.id, users.username, users.role, users.department,
                       users.active
                FROM sessions JOIN users ON users.id = sessions.user_id
                WHERE sessions.token_hash = %s AND sessions.expires_at > %s
                  AND users.active = TRUE
                """,
                (_token_hash(raw_token), now),
            ).fetchone()
        if row is None:
            return None
        return AuthUser(
            id=row["id"], username=row["username"], role=row["role"],
            department=row["department"], active=bool(row["active"]),
        )

    def delete_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM sessions WHERE token_hash = %s",
                (_token_hash(raw_token),),
            )

    def list_users(self) -> list[ManagedUser]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT id, username, role, department, active, system_account,
                          created_at
                   FROM users
                   ORDER BY system_account DESC, LOWER(username)"""
            ).fetchall()
        return [_managed_user(row) for row in rows]

    def get_user(self, user_id: int) -> ManagedUser | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT id, username, role, department, active, system_account,
                          created_at
                   FROM users WHERE id = %s""",
                (user_id,),
            ).fetchone()
        return _managed_user(row) if row is not None else None

    def create_user(
        self, username: str, password: str, role: str, department: str
    ) -> ManagedUser:
        username = username.strip()
        _validate_account(username, password, role, department)
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """INSERT INTO users (
                           username, password_hash, role, department, active,
                           system_account, created_at
                       )
                       VALUES (%s, %s, %s, %s, TRUE, FALSE, %s)
                       RETURNING id""",
                    (
                        username,
                        _hash_password(password),
                        role,
                        department,
                        datetime.now(UTC),
                    ),
                ).fetchone()
                if row is None:
                    raise RuntimeError("created user did not return an id")
                user_id = int(row["id"])
        except UniqueViolation as error:
            raise DuplicateUsernameError(username) from error
        created = self.get_user(user_id)
        if created is None:
            raise RuntimeError("created user could not be reloaded")
        return created

    def update_user(
        self,
        user_id: int,
        *,
        role: str | None = None,
        department: str | None = None,
        active: bool | None = None,
    ) -> ManagedUser:
        current = self.get_user(user_id)
        if current is None:
            raise UserNotFoundError(user_id)
        next_role = role if role is not None else current.role
        next_department = department if department is not None else current.department
        _validate_account(
            current.username, "unchanged-password", next_role, next_department
        )
        next_active = current.active if active is None else active
        with self._connect() as connection:
            connection.execute(
                """UPDATE users
                   SET role = %s, department = %s, active = %s
                   WHERE id = %s""",
                (next_role, next_department, next_active, user_id),
            )
            if not next_active:
                connection.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))
        updated = self.get_user(user_id)
        if updated is None:
            raise UserNotFoundError(user_id)
        return updated

    def reset_password(self, user_id: int, password: str) -> None:
        if len(password) < 8:
            raise ValueError("password must contain at least 8 characters")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE users SET password_hash = %s WHERE id = %s",
                (_hash_password(password), user_id),
            )
            if cursor.rowcount == 0:
                raise UserNotFoundError(user_id)
            connection.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,))

    def delete_user(self, user_id: int) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM users WHERE id = %s", (user_id,))
        return cursor.rowcount > 0

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id BIGSERIAL PRIMARY KEY,
                    username VARCHAR(64) NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'admin')),
                    department TEXT NOT NULL DEFAULT 'general',
                    active BOOLEAN NOT NULL DEFAULT TRUE,
                    system_account BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash CHAR(64) PRIMARY KEY,
                    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS sessions_user_id_idx ON sessions(user_id);
                """
            )

    def _upsert_configured_user(
        self, username: str, password: str, role: str, department: str
    ) -> None:
        username = username.strip()
        if not username or not password:
            raise ValueError("initial username and password cannot be empty")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO users (
                    username, password_hash, role, department, active,
                    system_account, created_at
                )
                VALUES (%s, %s, %s, %s, TRUE, TRUE, %s)
                ON CONFLICT(username) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    role = excluded.role,
                    department = excluded.department,
                    active = TRUE,
                    system_account = TRUE
                """,
                (
                    username, _hash_password(password), role, department.strip(),
                    datetime.now(UTC),
                ),
            )

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(
            self.database_url,
            connect_timeout=3,
            row_factory=dict_row,
        )


class MemoryAuthStore:
    """In-process AuthStore substitute used by isolated unit tests."""

    def __init__(
        self,
        *,
        admin_username: str,
        admin_password: str,
        user_username: str,
        user_password: str,
        admin_department: str = "executive",
        user_department: str = "rd",
    ) -> None:
        self._users: dict[int, dict[str, Any]] = {}
        self._passwords: dict[int, str] = {}
        self._sessions: dict[str, tuple[int, datetime]] = {}
        self._next_id = 1
        self._add_user(
            admin_username, admin_password, "admin", admin_department, True
        )
        self._add_user(user_username, user_password, "user", user_department, True)

    def healthcheck(self) -> None:
        return None

    def authenticate(self, username: str, password: str) -> AuthUser | None:
        for user_id, row in self._users.items():
            if (
                row["username"] == username.strip()
                and row["active"]
                and self._passwords[user_id] == password
            ):
                return self._auth_user(row)
        return None

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        self._sessions[_token_hash(token)] = (
            user_id,
            datetime.now(UTC) + timedelta(hours=SESSION_HOURS),
        )
        return token

    def user_for_session(self, raw_token: str | None) -> AuthUser | None:
        if not raw_token:
            return None
        session = self._sessions.get(_token_hash(raw_token))
        if session is None:
            return None
        user_id, expires_at = session
        row = self._users.get(user_id)
        if expires_at <= datetime.now(UTC) or row is None or not row["active"]:
            self._sessions.pop(_token_hash(raw_token), None)
            return None
        return self._auth_user(row)

    def delete_session(self, raw_token: str | None) -> None:
        if raw_token:
            self._sessions.pop(_token_hash(raw_token), None)

    def list_users(self) -> list[ManagedUser]:
        rows = sorted(
            self._users.values(),
            key=lambda row: (not row["system_account"], row["username"].lower()),
        )
        return [_managed_user(row) for row in rows]

    def get_user(self, user_id: int) -> ManagedUser | None:
        row = self._users.get(user_id)
        return _managed_user(row) if row is not None else None

    def create_user(
        self, username: str, password: str, role: str, department: str
    ) -> ManagedUser:
        username = username.strip()
        _validate_account(username, password, role, department)
        if any(row["username"] == username for row in self._users.values()):
            raise DuplicateUsernameError(username)
        user_id = self._add_user(username, password, role, department, False)
        return self.get_user(user_id)  # type: ignore[return-value]

    def update_user(
        self,
        user_id: int,
        *,
        role: str | None = None,
        department: str | None = None,
        active: bool | None = None,
    ) -> ManagedUser:
        row = self._users.get(user_id)
        if row is None:
            raise UserNotFoundError(user_id)
        next_role = role if role is not None else row["role"]
        next_department = department if department is not None else row["department"]
        _validate_account(row["username"], "unchanged-password", next_role, next_department)
        row["role"] = next_role
        row["department"] = next_department
        if active is not None:
            row["active"] = active
        if not row["active"]:
            self._delete_user_sessions(user_id)
        return _managed_user(row)

    def reset_password(self, user_id: int, password: str) -> None:
        if len(password) < 8:
            raise ValueError("password must contain at least 8 characters")
        if user_id not in self._users:
            raise UserNotFoundError(user_id)
        self._passwords[user_id] = password
        self._delete_user_sessions(user_id)

    def delete_user(self, user_id: int) -> bool:
        existed = self._users.pop(user_id, None) is not None
        self._passwords.pop(user_id, None)
        self._delete_user_sessions(user_id)
        return existed

    def _add_user(
        self,
        username: str,
        password: str,
        role: str,
        department: str,
        system_account: bool,
    ) -> int:
        user_id = self._next_id
        self._next_id += 1
        self._users[user_id] = {
            "id": user_id,
            "username": username.strip(),
            "role": role,
            "department": department,
            "active": True,
            "system_account": system_account,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._passwords[user_id] = password
        return user_id

    def _delete_user_sessions(self, user_id: int) -> None:
        for token_hash, (session_user_id, _) in list(self._sessions.items()):
            if session_user_id == user_id:
                self._sessions.pop(token_hash, None)

    @staticmethod
    def _auth_user(row: Mapping[str, Any]) -> AuthUser:
        return AuthUser(
            id=int(row["id"]),
            username=str(row["username"]),
            role=str(row["role"]),
            department=str(row["department"]),
            active=bool(row["active"]),
        )


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_hex, expected_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        actual = pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(actual.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def _token_hash(raw_token: str) -> str:
    return sha256(raw_token.encode("utf-8")).hexdigest()


def _managed_user(row: Mapping[str, Any]) -> ManagedUser:
    created_at = row["created_at"]
    return ManagedUser(
        id=row["id"],
        username=row["username"],
        role=row["role"],
        department=row["department"],
        active=bool(row["active"]),
        system_account=bool(row["system_account"]),
        created_at=(
            created_at.isoformat()
            if isinstance(created_at, datetime)
            else str(created_at)
        ),
    )


def _validate_account(
    username: str, password: str, role: str, department: str
) -> None:
    if not username or len(username) > 64:
        raise ValueError("username must contain 1 to 64 characters")
    if len(password) < 8:
        raise ValueError("password must contain at least 8 characters")
    if role not in {"user", "admin"}:
        raise ValueError("invalid role")
    if not department.strip():
        raise ValueError("department cannot be empty")
