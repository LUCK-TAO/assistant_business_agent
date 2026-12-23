"""Small project configuration loader.

The project deliberately keeps configuration simple for beginners: values in
the root ``.env`` file are loaded once when the API starts. Existing operating
system environment variables take precedence.
"""

from os import environ
from pathlib import Path


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs without adding another dependency."""

    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        environ.setdefault(key, value)
