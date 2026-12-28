"""Secret storage backends (OS keyring, env, memory) and log/debug redaction."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Protocol, runtime_checkable

SERVICE_NAMESPACE = "wow-voice-remaker"

_BEARER_RE = re.compile(r"(?i)(authorization\s*:\s*bearer\s+|bearer\s+)([A-Za-z0-9._~+/=-]{8,})")
_SK_TOKEN_RE = re.compile(r"\b(sk-[A-Za-z0-9_-]{8,})\b")
_KEY_PARAM_RE = re.compile(r"(?i)(api[_-]?key|token|secret)\s*([=:])\s*([^\s,'\"};]{6,})")


@runtime_checkable
class SecretStore(Protocol):
    """Abstract store for API credentials (never persisted in SQLite or config JSON)."""

    def get_secret(self, key: str) -> str | None: ...

    def set_secret(self, key: str, value: str) -> None: ...

    def delete_secret(self, key: str) -> None: ...


class MemorySecretStore:
    """In-memory SecretStore for deterministic tests."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._data: dict[str, str] = dict(initial or {})

    def get_secret(self, key: str) -> str | None:
        return self._data.get(key)

    def set_secret(self, key: str, value: str) -> None:
        self._data[key] = value

    def delete_secret(self, key: str) -> None:
        self._data.pop(key, None)


class EnvSecretStore:
    """Environment-variable backed SecretStore (prefix WOW_VR_SECRET_)."""

    def __init__(self, prefix: str = "WOW_VR_SECRET_") -> None:
        self._prefix = prefix

    def _env_name(self, key: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9]+", "_", key).upper().strip("_")
        return f"{self._prefix}{normalized}"

    def get_secret(self, key: str) -> str | None:
        return os.environ.get(self._env_name(key))

    def set_secret(self, key: str, value: str) -> None:
        os.environ[self._env_name(key)] = value

    def delete_secret(self, key: str) -> None:
        os.environ.pop(self._env_name(key), None)


class KeyringSecretStore:
    """OS keyring backed SecretStore using lazy optional `keyring` import."""

    def __init__(self, service_name: str = SERVICE_NAMESPACE) -> None:
        self._service_name = service_name

    @staticmethod
    def is_available() -> bool:
        try:
            import keyring  # type: ignore[import-not-found]
        except ImportError:
            return False
        return keyring.get_keyring() is not None

    def get_secret(self, key: str) -> str | None:
        import keyring  # type: ignore[import-not-found]

        return keyring.get_password(self._service_name, key)

    def set_secret(self, key: str, value: str) -> None:
        import keyring  # type: ignore[import-not-found]

        keyring.set_password(self._service_name, key, value)

    def delete_secret(self, key: str) -> None:
        import keyring  # type: ignore[import-not-found]

        try:
            keyring.delete_password(self._service_name, key)
        except Exception:
            pass


def get_default_secret_store() -> SecretStore:
    """Return OS keyring store when installed, falling back safely to EnvSecretStore."""
    if KeyringSecretStore.is_available():
        return KeyringSecretStore()
    return EnvSecretStore()


class LogRedactor(logging.Filter):
    """Redacts API secrets, bearer tokens, sk- keys, and private root paths from logs."""

    def __init__(
        self,
        *,
        secrets: tuple[str, ...] = (),
        private_paths: tuple[Path | str, ...] = (),
    ) -> None:
        super().__init__()
        self._secrets: list[str] = [s for s in secrets if s]
        self._private_paths: list[str] = [
            str(Path(p).resolve()) if isinstance(p, Path) else str(p)
            for p in private_paths
            if str(p)
        ]

    def register_secret(self, secret: str) -> None:
        if secret and secret not in self._secrets:
            self._secrets.append(secret)

    def register_private_path(self, path: Path | str) -> None:
        rendered = str(path)
        if rendered and rendered not in self._private_paths:
            self._private_paths.append(rendered)

    def redact_text(self, text: str) -> str:
        out = text
        for secret in sorted(self._secrets, key=len, reverse=True):
            out = out.replace(secret, "[REDACTED_SECRET]")
        for path_str in sorted(self._private_paths, key=len, reverse=True):
            out = out.replace(path_str, "[REDACTED_PATH]")
        out = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", out)
        out = _SK_TOKEN_RE.sub("[REDACTED_TOKEN]", out)
        out = _KEY_PARAM_RE.sub(r"\1\2[REDACTED_SECRET]", out)
        return out

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self.redact_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact_text(a) if isinstance(a, str) else a for a in record.args
                )
        return True
