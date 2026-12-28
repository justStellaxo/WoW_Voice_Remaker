"""Secret storage backends (OS keyring, env, memory) and log/debug redaction."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from wow_voice_remaker.domain import RemakerError

SERVICE_NAMESPACE = "wow-voice-remaker"

_BEARER_RE = re.compile(r"(?i)(authorization\s*:\s*bearer\s+|bearer\s+)([A-Za-z0-9._~+/=-]{8,})")
_SK_TOKEN_RE = re.compile(r"\b(sk-[A-Za-z0-9_-]{8,})\b")
_KEY_PARAM_RE = re.compile(
    r"""(?i)((?:api[_-]?key|token|secret|password)["']?\s*[=:]\s*["']?)([^\s,'"\]};]{6,})"""
)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9_-]{8,}\b")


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


class _SessionSecretStore:
    """Read configured environment defaults and keep interactive edits in memory."""

    def __init__(self) -> None:
        self._env = EnvSecretStore()
        self._overrides: dict[str, str | None] = {}

    def get_secret(self, key: str) -> str | None:
        if key in self._overrides:
            return self._overrides[key]
        return self._env.get_secret(key)

    def set_secret(self, key: str, value: str) -> None:
        self._overrides[key] = value

    def delete_secret(self, key: str) -> None:
        self._overrides[key] = None


class KeyringSecretStore:
    """OS keyring backed SecretStore using lazy optional `keyring` import."""

    def __init__(self, service_name: str = SERVICE_NAMESPACE) -> None:
        self._service_name = service_name

    @staticmethod
    def is_available() -> bool:
        try:
            import keyring  # type: ignore[import-not-found]
            return keyring.get_keyring().priority > 0
        except Exception:
            # Importable packages may only provide a fail backend on headless systems.
            return False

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
        except Exception as exc:
            if self.get_secret(key) is not None:
                raise RemakerError("The OS keyring could not delete this credential") from exc


def get_default_secret_store() -> SecretStore:
    """Use a usable OS keyring or keep new credentials in the current session."""
    if KeyringSecretStore.is_available():
        return KeyringSecretStore()
    return _SessionSecretStore()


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
        out = _HF_TOKEN_RE.sub("[REDACTED_TOKEN]", out)
        out = _KEY_PARAM_RE.sub(r"\1[REDACTED_SECRET]", out)
        return out

    def redact_fields(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self.redact_fields(child) for key, child in value.items()}
        if isinstance(value, list):
            return [self.redact_fields(child) for child in value]
        if isinstance(value, str):
            return self.redact_text(value)
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        # Redact the rendered message so nested arguments and split headers are covered.
        record.msg = self.redact_text(record.getMessage())
        record.args = ()
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = self.redact_text(record.exc_text)
            record.exc_info = None
        if record.stack_info:
            record.stack_info = self.redact_text(record.stack_info)
        return True
