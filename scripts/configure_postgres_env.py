"""Safely add local PostgreSQL settings to the ignored .env file."""

from __future__ import annotations

from pathlib import Path
import secrets
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"


def main() -> None:
    values = _read_env(ENV_PATH)
    password = values.get("POSTGRES_PASSWORD") or secrets.token_urlsafe(32)
    database = values.get("POSTGRES_DB", "enterprise_assistant")
    username = values.get("POSTGRES_USER", "knowledge_assistant")
    host_port = values.get("POSTGRES_HOST_PORT", "5433")
    updates = {
        "POSTGRES_DB": database,
        "POSTGRES_USER": username,
        "POSTGRES_PASSWORD": password,
        "POSTGRES_HOST_PORT": host_port,
        "DATABASE_URL": (
            f"postgresql://{quote(username, safe='')}:{quote(password, safe='')}"
            f"@127.0.0.1:{host_port}/{quote(database, safe='')}"
        ),
    }
    _update_env(ENV_PATH, updates)
    print("PostgreSQL 环境配置已写入 .env（密码未显示）。")


def _read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def _update_env(path: Path, updates: dict[str, str]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    remaining = dict(updates)
    output: list[str] = []
    for line in lines:
        stripped = line.strip()
        key = stripped.split("=", 1)[0].strip() if "=" in stripped else ""
        if key in remaining and not stripped.startswith("#"):
            output.append(f"{key}={remaining.pop(key)}")
        else:
            output.append(line)
    if remaining:
        if output and output[-1] != "":
            output.append("")
        output.append("# PostgreSQL authentication database (generated locally).")
        output.extend(f"{key}={value}" for key, value in remaining.items())
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
