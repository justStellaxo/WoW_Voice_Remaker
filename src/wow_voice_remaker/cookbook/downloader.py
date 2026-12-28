"""Pure-Python stdlib one-click Hugging Face model provisioner & offline mock server.

Zero third-party dependencies. Downloads and stages model files with
SHA-256 verification, live progress callbacks, cooperative cancellation,
mandatory upstream license gating, strict path-traversal rejection, and
automatic SecretStore token redaction.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import os
import posixpath
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.cookbook.matcher import (
    CookbookPreset,
    load_cookbook_presets,
)
from wow_voice_remaker.cookbook.model_files import (
    RECEIPT_NAME,
    WEIGHT_EXTENSIONS,
    model_directory,
    model_file_path,
    model_installation_lock,
    require_offline_files,
)
from wow_voice_remaker.domain import (
    ModelRecipe,
    ModelTier,
    ProvenanceError,
    RemakerError,
    SecurityError,
    sha256_bytes,
    sha256_file,
    strict_json_object,
    utc_now_iso,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.security.secrets import (
    LogRedactor,
    SecretStore,
    get_default_secret_store,
)

DEFAULT_HF_HUB_BASE_URL = "https://huggingface.co"
HF_TOKEN_SECRET_KEY = "hf_token"

_SAFE_MODEL_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".safetensors",
        ".bin",
        ".gguf",
        ".onnx",
        ".json",
        ".txt",
        ".model",
        ".tiktoken",
        ".vocab",
        ".merges",
        ".jinja",
        ".yaml",
        ".yml",
        ".md",
        ".spm",
        ".wav",
        ".flac",
    }
)
_SAFE_EXACT_FILENAMES: frozenset[str] = frozenset(
    {
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        "NOTICE",
        "NOTICE.txt",
        "README",
        "README.md",
    }
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")



class DownloadCancelledError(RemakerError):
    """Raised when a model provisioning operation is cancelled by the user."""


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """Live progress snapshot emitted while provisioning a Hugging Face recipe."""

    recipe_id: str
    current_file: str
    files_done: int
    files_total: int
    bytes_done: int
    bytes_total: int
    percent: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "current_file": self.current_file,
            "files_done": self.files_done,
            "files_total": self.files_total,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "percent": round(self.percent, 2),
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class ProvisionedFileRecord:
    """Verified downloaded file metadata persisted in `provision_receipt.json`."""

    path: str
    size: int
    sha256: str
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "sha256": self.sha256,
            "skipped": self.skipped,
        }


@dataclass(frozen=True, slots=True)
class ProvisionResult:
    """Result summary for provisioning a single model recipe."""

    recipe_id: str
    model_identifier: str
    revision: str
    target_dir: Path
    receipt_path: Path | None
    files: tuple[ProvisionedFileRecord, ...]
    downloaded_files: int
    skipped_files: int
    total_bytes: int
    status: str
    dry_run: bool = False
    external_runtime_note: str | None = None

    def receipt_summary(self) -> dict[str, Any]:
        """Retain the model revision and receipt location across activation."""
        return {
            "model_identifier": self.model_identifier,
            "revision": self.revision,
            "target_dir": str(self.target_dir),
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "status": self.status,
            "total_bytes": self.total_bytes,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "model_identifier": self.model_identifier,
            "revision": self.revision,
            "target_dir": str(self.target_dir),
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "files": [f.to_dict() for f in self.files],
            "downloaded_files": self.downloaded_files,
            "skipped_files": self.skipped_files,
            "total_bytes": self.total_bytes,
            "status": self.status,
            "dry_run": self.dry_run,
            "external_runtime_note": self.external_runtime_note,
        }


@dataclass(frozen=True, slots=True)
class PresetProvisionResult:
    """Aggregated provisioning summary for a complete cookbook preset."""

    preset_id: str
    results: tuple[ProvisionResult, ...]
    cookbook_state_path: Path | None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "results": [r.to_dict() for r in self.results],
            "cookbook_state_path": (
                str(self.cookbook_state_path) if self.cookbook_state_path else None
            ),
            "dry_run": self.dry_run,
        }


def default_models_root() -> Path:
    """Return the default user-local directory for provisioned model weights."""
    override = os.environ.get("WOW_VR_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".cache" / "wow-voice-remaker" / "models").resolve()


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:10]}.tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RemakerError(f"Failed to write JSON file {target}: {exc}") from exc
    return target


def _superseded_runtime_files(
    folder: Path,
    records: Sequence[ProvisionedFileRecord],
    receipt: Mapping[str, Any],
) -> list[Path]:
    """Identify unchanged, previously provisioned runtime inputs no longer supplied."""
    manifest = model_file_path(folder, RECEIPT_NAME)
    if not manifest.is_file():
        return []
    try:
        previous = strict_json_object(manifest.read_text("utf-8"))
    except (ValueError, RecursionError):
        return []
    identity = ("schema_version", "status", "recipe_id", "model_identifier", "revision")
    if (
        any(previous.get(key) != receipt[key] for key in identity)
        or not isinstance(previous.get("files"), list)
    ):
        return []
    current = {record.path.casefold(): record.path for record in records}
    retired: set[Path] = set()
    for item in previous["files"]:
        if (
            not isinstance(item, dict) or not isinstance(item.get("path"), str)
            or type(item.get("size")) is not int
        ):
            continue
        name = item["path"]
        if (
            name.casefold() == RECEIPT_NAME.casefold()
            or not _is_allowed_model_file(name, allow_python_code=True)
            or Path(name).suffix.lower() in {"", ".md", ".txt", ".wav", ".flac"}
        ):
            continue
        replacement = current.get(name.casefold())
        if name == replacement:
            continue
        candidate = model_file_path(folder, name)
        if not candidate.is_file() or candidate.stat().st_size != item.get("size"):
            continue
        if replacement is not None:
            new_path = model_file_path(folder, replacement)
            if new_path.exists() and new_path.samefile(candidate):
                continue
        if sha256_file(candidate) == item.get("sha256"):
            retired.add(candidate)
    return sorted(retired)


def _publish_download(
    folder: Path,
    staging: Path,
    records: Sequence[ProvisionedFileRecord],
    receipt: Mapping[str, Any],
) -> None:
    """Replace verified files together, publishing the receipt last as the commit point."""
    backups = Path(tempfile.mkdtemp(prefix=".previous-", dir=folder.parent))
    installed: list[tuple[Path, Path | None]] = []
    preserve = False
    try:
        for obsolete in _superseded_runtime_files(folder, records, receipt):
            backup = backups / str(len(installed))
            os.replace(obsolete, backup)
            installed.append((obsolete, backup))
        for record in records:
            if record.skipped:
                continue
            target = model_file_path(folder, record.path)
            backup = None
            if target.exists():
                if not target.is_file():
                    raise SecurityError("Model file destination is not a regular file")
                backup = backups / str(len(installed))
                try:
                    os.link(target, backup)
                except OSError:
                    # Some removable filesystems do not support hard links.
                    shutil.copy2(target, backup)
            os.replace(staging / record.path, target)
            installed.append((target, backup))
        _atomic_write_json(model_file_path(folder, RECEIPT_NAME), receipt)
    except BaseException as exc:
        for target, backup in reversed(installed):
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except OSError:
                preserve = True
        if preserve:
            raise RemakerError(
                f"Model rollback incomplete. Recovery files retained at {backups}"
            ) from exc
        raise
    finally:
        if not preserve:
            shutil.rmtree(backups, ignore_errors=True)


def save_cookbook_state(project_root: Path | str, state: Mapping[str, Any]) -> Path:
    """Atomically save `<project_root>/cookbook_state.json` (never stores secrets)."""
    root = Path(project_root).expanduser().resolve()
    return _atomic_write_json(root / "cookbook_state.json", _sanitize_state(state))


def _sanitize_state(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _sanitize_state(child) for key, child in value.items()
            if not any(k in key.casefold() for k in ("token", "password", "secret", "api_key"))
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_state(child) for child in value]
    return value


def load_cookbook_state(project_root: Path | str | None) -> dict[str, Any] | None:
    """Load `<project_root>/cookbook_state.json` if present."""
    if project_root is None:
        return None
    target = Path(project_root).expanduser().resolve() / "cookbook_state.json"
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return _sanitize_state(data) if isinstance(data, dict) else None


def _is_allowed_model_file(rel_path: str, *, allow_python_code: bool) -> bool:
    name = posixpath.basename(rel_path)
    if name.startswith("."):
        return False
    if name in _SAFE_EXACT_FILENAMES:
        return True
    suffix = Path(name).suffix.lower()
    if suffix in _SAFE_MODEL_EXTENSIONS:
        return True
    if allow_python_code and suffix == ".py":
        return True
    return False


def _extract_expected_sha256(entry: Mapping[str, Any]) -> str | None:
    direct = entry.get("sha256")
    if isinstance(direct, str) and _SHA256_HEX_RE.match(direct.strip()):
        return direct.strip().lower()
    lfs = entry.get("lfs")
    if isinstance(lfs, Mapping):
        oid = lfs.get("oid")
        if isinstance(oid, str) and _SHA256_HEX_RE.match(oid.strip()):
            return oid.strip().lower()
    return None


def _is_external_runtime_identifier(recipe: ModelRecipe) -> bool:
    """Return True for non-Hugging-Face external runtime identifiers like `qwen3.8:27b-q4`."""
    return ":" in recipe.model_identifier and "/" not in recipe.model_identifier


class HuggingFaceProvisioner:
    """Pure-Python stdlib one-click model downloader and verifier for Hugging Face Hub."""

    def __init__(
        self,
        *,
        models_root: Path | str | None = None,
        hf_hub_base_url: str = DEFAULT_HF_HUB_BASE_URL,
        secret_store: SecretStore | None = None,
        registry: RecipeRegistry | None = None,
        logger: logging.Logger | None = None,
        redactor: LogRedactor | None = None,
        timeout_s: float = 30.0,
        chunk_size: int = 65536,
    ) -> None:
        self.models_root = (
            Path(models_root).expanduser().resolve()
            if models_root is not None
            else default_models_root()
        )
        self.hf_hub_base_url = hf_hub_base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.hf_hub_base_url)
        local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
            or (parsed.scheme != "https" and not (local and parsed.scheme == "http"))
        ):
            raise SecurityError("Model downloads require HTTPS or a local test endpoint")
        self.secret_store = secret_store or get_default_secret_store()
        self.registry = registry or RecipeRegistry.load_default()
        self.timeout_s = float(timeout_s)
        self.chunk_size = max(1024, int(chunk_size))
        self.redactor = redactor or LogRedactor()
        self.logger = logger or logging.getLogger("wow_voice_remaker.cookbook.downloader")
        if self.redactor not in self.logger.filters:
            self.logger.addFilter(self.redactor)
        self._get_hf_token()

    def _get_hf_token(self) -> str | None:
        token = self.secret_store.get_secret(HF_TOKEN_SECRET_KEY)
        if token:
            cleaned = token.strip()
            if cleaned:
                self.redactor.register_secret(cleaned)
                return cleaned
        return None

    def _request(
        self, url: str, token: str | None, *, range_start: int = 0
    ) -> urllib.request.Request:
        headers = {
            "User-Agent": "wow-voice-remaker/0.1",
            "Accept": "application/json, application/octet-stream;q=0.9",
        }
        if range_start > 0:
            headers["Range"] = f"bytes={range_start}-"
        request = urllib.request.Request(url, headers=headers, method="GET")
        if token:
            # Downloads can be redirected to a separate file host.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        return request

    def validate_license_gate(
        self,
        recipe: ModelRecipe,
        *,
        license_accepted: bool,
        remote_code_acknowledged: bool = False,
    ) -> None:
        """Enforce mandatory upstream license & remote-code confirmation before download."""
        if license_accepted is not True:
            raise ProvenanceError(
                f"Download blocked for {recipe.id!r}: upstream license ({recipe.license_id}) "
                "must be explicitly reviewed and accepted before downloading weights."
            )
        if recipe.requires_remote_code and remote_code_acknowledged is not True:
            raise ProvenanceError(
                f"Download blocked for {recipe.id!r}: recipe requires executing remote "
                "upstream code and must be explicitly acknowledged."
            )
        if recipe.requires_auth and not self._get_hf_token():
            raise ProvenanceError(
                f"Download blocked for {recipe.id!r}: gated repository requires a "
                "Hugging Face access token stored in SecretStore."
            )

    def list_repo_files(
        self,
        recipe: ModelRecipe,
        *,
        revision: str,
        remote_code_acknowledged: bool = False,
        token: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query `{hf_hub_base_url}/api/models/{model_id}/tree/{revision}` and validate paths."""
        quoted_model = urllib.parse.quote(recipe.model_identifier, safe="/")
        quoted_rev = urllib.parse.quote(revision, safe="")
        url = f"{self.hf_hub_base_url}/api/models/{quoted_model}/tree/{quoted_rev}?recursive=true"

        target_dir = model_directory(self.models_root, recipe, revision)
        origin = urllib.parse.urlsplit(url)
        entries: list[Any] = []
        pages: set[str] = set()
        while url:
            if url in pages:
                raise RemakerError("Repeated model tree page")
            pages.add(url)
            try:
                with urllib.request.urlopen(self._request(url, token), timeout=self.timeout_s) as r:
                    page = json.loads(r.read().decode("utf-8"))
                    links = r.headers.get("Link", "")
            except urllib.error.HTTPError as exc:
                exc.close()
                raise RemakerError(f"HTTP {exc.code} listing files for {recipe.id}") from exc
            except (urllib.error.URLError, OSError, ValueError) as exc:
                detail = self.redactor.redact_text(f"Error listing files for {recipe.id}: {exc}")
                raise RemakerError(detail) from exc
            if not isinstance(page, list):
                raise RemakerError("Hugging Face tree API response must be a JSON list")
            entries.extend(page)
            match = re.search(r'<([^<>]+)>\s*;\s*rel="?next"?', links, re.IGNORECASE)
            if not match:
                break
            url = urllib.parse.urljoin(url, match[1])
            parsed = urllib.parse.urlsplit(url)
            if (parsed.scheme, parsed.netloc, parsed.path) != (
                origin.scheme, origin.netloc, origin.path
            ):
                raise SecurityError("Unexpected model tree pagination destination")

        allow_py = recipe.requires_remote_code and remote_code_acknowledged is True
        seen = {RECEIPT_NAME.casefold()}
        filtered: list[dict[str, Any]] = []

        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            entry_type = str(entry.get("type", "file")).strip().lower()
            if entry_type != "file":
                continue

            raw_path = entry.get("path")
            if not isinstance(raw_path, str):
                raise SecurityError(f"Repository tree entry missing string 'path': {entry!r}")

            # Always run path-traversal check BEFORE extension filtering
            model_file_path(target_dir, raw_path)
            if not _is_allowed_model_file(raw_path, allow_python_code=allow_py):
                continue
            if raw_path.casefold() in seen:
                raise SecurityError(f"Duplicate or reserved model file: {raw_path!r}")
            seen.add(raw_path.casefold())

            size_val = entry.get("size")
            lfs = entry.get("lfs")
            if isinstance(lfs, Mapping) and isinstance(lfs.get("size"), int):
                size_val = lfs["size"]
            if size_val is not None and (type(size_val) is not int or size_val < 0):
                raise SecurityError("Invalid model file size")

            filtered.append(
                {
                    "path": raw_path,
                    "size": size_val,
                    "sha256": _extract_expected_sha256(entry),
                }
            )

        filtered.sort(key=lambda item: item["path"])
        return filtered

    def _download_single_file(
        self,
        *,
        recipe: ModelRecipe,
        revision: str,
        rel_path: str,
        target_path: Path,
        staging: Path,
        expected_sha256: str | None,
        expected_size: int | None,
        token: str | None,
        cancel_event: threading.Event | None,
        on_chunk: Callable[[int], None],
    ) -> tuple[int, str]:
        quoted_model = urllib.parse.quote(recipe.model_identifier, safe="/")
        quoted_rev = urllib.parse.quote(revision, safe="")
        quoted_rel = urllib.parse.quote(rel_path, safe="/")
        url = f"{self.hf_hub_base_url}/{quoted_model}/resolve/{quoted_rev}/{quoted_rel}"

        target_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = target_path.with_name(target_path.name + ".part")

        if part_path.is_symlink() or (
            part_path.exists() and (not part_path.is_file() or part_path.stat().st_nlink > 1)
        ):
            raise SecurityError("Refusing to overwrite a linked or special download")
        existing_part_size = part_path.stat().st_size if part_path.is_file() else 0
        if expected_sha256 is None or (
            expected_size is not None and existing_part_size >= expected_size
        ):
            existing_part_size = 0
        req = self._request(url, token, range_start=existing_part_size)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status_code = getattr(resp, "status", 200)
                append_mode = existing_part_size > 0 and status_code == 206
                if status_code == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    prefix = f"bytes {existing_part_size}-"
                    if not append_mode or not content_range.startswith(prefix):
                        raise SecurityError("Unexpected range in partial download")
                    on_chunk(existing_part_size)
                mode = "ab" if append_mode else "wb"
                with part_path.open(mode) as handle:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise DownloadCancelledError(
                                f"Provisioning cancelled while downloading {rel_path}"
                            )
                        chunk = resp.read(self.chunk_size)
                        if not chunk:
                            break
                        if expected_size is not None and handle.tell() + len(chunk) > expected_size:
                            raise SecurityError("Model download exceeds its declared size")
                        handle.write(chunk)
                        on_chunk(len(chunk))
        except (DownloadCancelledError, SecurityError):
            part_path.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as exc:
            part_path.unlink(missing_ok=True)
            try:
                detail = self.redactor.redact_text(
                    f"HTTP {exc.code} downloading {rel_path} for {recipe.id}: {exc.reason}"
                )
            finally:
                exc.close()
            raise RemakerError(detail) from exc
        except (urllib.error.URLError, OSError) as exc:
            part_path.unlink(missing_ok=True)
            detail = self.redactor.redact_text(
                f"Download error for {rel_path} ({recipe.id}): {exc}"
            )
            raise RemakerError(detail) from exc

        actual_size = part_path.stat().st_size
        if actual_size == 0 and target_path.suffix.lower() in WEIGHT_EXTENSIONS:
            part_path.unlink(missing_ok=True)
            raise SecurityError("Downloaded model weights are empty")
        if expected_size is not None and actual_size != expected_size:
            part_path.unlink(missing_ok=True)
            raise SecurityError(f"Incomplete model download: expected {expected_size} bytes")
        actual_sha256 = sha256_file(part_path)
        if expected_sha256 is not None and actual_sha256.lower() != expected_sha256.lower():
            part_path.unlink(missing_ok=True)
            raise SecurityError(
                f"SHA-256 verification failed for {recipe.id}/{rel_path}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )

        staged = model_file_path(staging, rel_path)
        staged.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part_path, staged)
        return actual_size, actual_sha256

    def provision_recipe(
        self,
        recipe_or_id: ModelRecipe | str,
        *,
        revision: str | None = None,
        license_accepted: bool = False,
        remote_code_acknowledged: bool = False,
        dry_run: bool = False,
        progress_callback: Callable[[DownloadProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ProvisionResult:
        """Download, SHA-256 verify, and record a receipt for a single model recipe."""
        recipe = (
            recipe_or_id
            if isinstance(recipe_or_id, ModelRecipe)
            else self.registry.get(recipe_or_id)
        )
        self.validate_license_gate(
            recipe,
            license_accepted=license_accepted,
            remote_code_acknowledged=remote_code_acknowledged,
        )

        resolved_revision = (revision or recipe.download_revision or "main").strip()
        target_dir = model_directory(self.models_root, recipe, resolved_revision)
        receipt_path = model_file_path(target_dir, RECEIPT_NAME)
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError(f"Provisioning cancelled for {recipe.id}")

        def _emit(
            current_file: str,
            files_done: int,
            files_total: int,
            bytes_done: int,
            bytes_total: int,
            status: str,
        ) -> None:
            if progress_callback is None:
                return
            if bytes_total > 0:
                pct = min(100.0, (bytes_done / bytes_total) * 100.0)
            elif files_total > 0:
                pct = min(100.0, (files_done / files_total) * 100.0)
            else:
                pct = 100.0 if status == "completed" else 0.0
            progress_callback(
                DownloadProgress(
                    recipe_id=recipe.id,
                    current_file=current_file,
                    files_done=files_done,
                    files_total=files_total,
                    bytes_done=bytes_done,
                    bytes_total=bytes_total,
                    percent=round(pct, 2),
                    status=status,
                )
            )

        # Built-in synthetic testing provider requires zero network downloads
        if recipe.default_tier == ModelTier.TESTING_MOCK:
            _emit("", 0, 0, 0, 0, "completed")
            if not dry_run:
                receipt_payload = {
                    "schema_version": "1.0",
                    "status": "verified",
                    "builtin": True,
                    "recipe_id": recipe.id,
                    "model_identifier": recipe.model_identifier,
                    "revision": resolved_revision,
                    "provisioned_at": utc_now_iso(),
                    "license": {
                        "license_id": recipe.license_id,
                        "license_url": recipe.license_url,
                        "commercial_allowed": recipe.commercial_allowed,
                        "requires_remote_code": recipe.requires_remote_code,
                        "disclosure_requirements": list(recipe.disclosure_requirements),
                        "license_accepted": True,
                        "remote_code_acknowledged": bool(remote_code_acknowledged),
                    },
                    "files": [],
                    "total_bytes": 0,
                }
                _atomic_write_json(receipt_path, receipt_payload)
            return ProvisionResult(
                recipe_id=recipe.id,
                model_identifier=recipe.model_identifier,
                revision=resolved_revision,
                target_dir=target_dir,
                receipt_path=None if dry_run else receipt_path,
                files=(),
                downloaded_files=0,
                skipped_files=0,
                total_bytes=0,
                status="completed",
                dry_run=dry_run,
            )

        # External runtime models (e.g., Ollama `qwen3.8:27b-q4`) are recorded cleanly
        if _is_external_runtime_identifier(recipe):
            note = (
                f"Managed via external runtime ({recipe.recommended_runtime}); "
                f"pull with `ollama pull {recipe.model_identifier}`."
            )
            _emit("", 0, 0, 0, 0, "completed")
            if not dry_run:
                receipt_payload = {
                    "schema_version": "1.0",
                    "status": "external_runtime_required",
                    "external_runtime": recipe.recommended_runtime,
                    "external_runtime_note": note,
                    "recipe_id": recipe.id,
                    "model_identifier": recipe.model_identifier,
                    "revision": resolved_revision,
                    "provisioned_at": utc_now_iso(),
                    "license": {
                        "license_id": recipe.license_id,
                        "license_url": recipe.license_url,
                        "commercial_allowed": recipe.commercial_allowed,
                        "requires_remote_code": recipe.requires_remote_code,
                        "disclosure_requirements": list(recipe.disclosure_requirements),
                        "license_accepted": True,
                        "remote_code_acknowledged": bool(remote_code_acknowledged),
                    },
                    "files": [],
                    "total_bytes": 0,
                }
                _atomic_write_json(receipt_path, receipt_payload)
            return ProvisionResult(
                recipe_id=recipe.id,
                model_identifier=recipe.model_identifier,
                revision=resolved_revision,
                target_dir=target_dir,
                receipt_path=None if dry_run else receipt_path,
                files=(),
                downloaded_files=0,
                skipped_files=0,
                total_bytes=0,
                status="dry_run" if dry_run else "external_runtime_required",
                dry_run=dry_run,
                external_runtime_note=note,
            )

        token = self._get_hf_token()
        self.logger.info(
            "Provisioning recipe %s (%s @ %s) into %s",
            recipe.id,
            recipe.model_identifier,
            resolved_revision,
            target_dir,
        )
        _emit("", 0, 0, 0, 0, "listing")

        if cancel_event is not None and cancel_event.is_set():
            _emit("", 0, 0, 0, 0, "cancelled")
            raise DownloadCancelledError(f"Provisioning cancelled before listing {recipe.id}")

        repo_files = self.list_repo_files(
            recipe,
            revision=resolved_revision,
            remote_code_acknowledged=remote_code_acknowledged,
            token=token,
        )
        if not any(
            Path(item["path"]).suffix.lower() in WEIGHT_EXTENSIONS and item["size"] != 0
            for item in repo_files
        ):
            raise SecurityError(f"Repository has no supported model weights for {recipe.id}")
        require_offline_files(recipe, {item["path"] for item in repo_files if item["size"] != 0})
        files_total = len(repo_files)
        bytes_total = sum(int(item["size"] or 0) for item in repo_files)

        if dry_run:
            planned = tuple(
                ProvisionedFileRecord(
                    path=str(item["path"]),
                    size=int(item["size"] or 0),
                    sha256=str(item["sha256"] or ""),
                    skipped=False,
                )
                for item in repo_files
            )
            _emit("", files_total, files_total, bytes_total, bytes_total, "completed")
            return ProvisionResult(
                recipe_id=recipe.id,
                model_identifier=recipe.model_identifier,
                revision=resolved_revision,
                target_dir=target_dir,
                receipt_path=None,
                files=planned,
                downloaded_files=0,
                skipped_files=0,
                total_bytes=bytes_total,
                status="dry_run",
                dry_run=True,
            )

        with (
            model_installation_lock(target_dir),
            tempfile.TemporaryDirectory(prefix=".staged-", dir=target_dir.parent) as tmp,
        ):
            staging = Path(tmp)
            records: list[ProvisionedFileRecord] = []
            downloaded_files = 0
            skipped_files = 0
            bytes_done = 0
            files_done = 0

            for item in repo_files:
                if cancel_event is not None and cancel_event.is_set():
                    _emit(
                        str(item["path"]),
                        files_done,
                        files_total,
                        bytes_done,
                        bytes_total,
                        "cancelled",
                    )
                    raise DownloadCancelledError(f"Provisioning cancelled for {recipe.id}")

                rel_path = str(item["path"])
                expected_sha = item["sha256"]
                target_path = model_file_path(target_dir, rel_path)

                # A local receipt cannot establish that an unhashed upstream file
                # stayed the same on a moving branch. Refresh those files.
                if expected_sha is not None and target_path.is_file():
                    current_size = target_path.stat().st_size
                    current_sha = sha256_file(target_path)
                    if current_sha == expected_sha and item["size"] in (None, current_size):
                        skipped_files += 1
                        files_done += 1
                        bytes_done += current_size
                        records.append(
                            ProvisionedFileRecord(
                                path=rel_path,
                                size=current_size,
                                sha256=current_sha,
                                skipped=True,
                            )
                        )
                        _emit(rel_path, files_done, files_total, bytes_done, bytes_total, "skipped")
                        continue

                _emit(rel_path, files_done, files_total, bytes_done, bytes_total, "downloading")
                file_bytes_before = bytes_done

                def _on_chunk(
                    chunk_len: int,
                    _rel: str = rel_path,
                    _done: int = files_done,
                ) -> None:
                    nonlocal bytes_done
                    bytes_done += chunk_len
                    _emit(_rel, _done, files_total, bytes_done, bytes_total, "downloading")

                try:
                    actual_size, actual_sha = self._download_single_file(
                        recipe=recipe,
                        revision=resolved_revision,
                        rel_path=rel_path,
                        target_path=target_path,
                        staging=staging,
                        expected_sha256=expected_sha,
                        expected_size=item["size"],
                        token=token,
                        cancel_event=cancel_event,
                        on_chunk=_on_chunk,
                    )
                except DownloadCancelledError:
                    _emit(rel_path, files_done, files_total, bytes_done, bytes_total, "cancelled")
                    raise
                except Exception:
                    _emit(rel_path, files_done, files_total, bytes_done, bytes_total, "failed")
                    raise

                bytes_done = file_bytes_before + actual_size
                downloaded_files += 1
                files_done += 1
                records.append(
                    ProvisionedFileRecord(
                        path=rel_path,
                        size=actual_size,
                        sha256=actual_sha,
                        skipped=False,
                    )
                )
                _emit(rel_path, files_done, files_total, bytes_done, bytes_total, "verifying")

            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError(f"Provisioning cancelled for {recipe.id}")
            total_actual_bytes = sum(rec.size for rec in records)
            require_offline_files(recipe, {rec.path for rec in records if rec.size > 0})
            receipt_payload = {
                "schema_version": "1.0",
                "status": "verified",
                "recipe_id": recipe.id,
                "model_identifier": recipe.model_identifier,
                "revision": resolved_revision,
                "provisioned_at": utc_now_iso(),
                "license": {
                    "license_id": recipe.license_id,
                    "license_url": recipe.license_url,
                    "commercial_allowed": recipe.commercial_allowed,
                    "requires_remote_code": recipe.requires_remote_code,
                    "disclosure_requirements": list(recipe.disclosure_requirements),
                    "license_accepted": True,
                    "remote_code_acknowledged": bool(remote_code_acknowledged),
                },
                "files": [
                    {"path": rec.path, "size": rec.size, "sha256": rec.sha256} for rec in records
                ],
                "total_bytes": total_actual_bytes,
            }
            _publish_download(target_dir, staging, records, receipt_payload)
        _emit("", files_done, files_total, total_actual_bytes, total_actual_bytes, "completed")

        return ProvisionResult(
            recipe_id=recipe.id,
            model_identifier=recipe.model_identifier,
            revision=resolved_revision,
            target_dir=target_dir,
            receipt_path=receipt_path,
            files=tuple(records),
            downloaded_files=downloaded_files,
            skipped_files=skipped_files,
            total_bytes=total_actual_bytes,
            status="completed",
            dry_run=False,
        )

    def provision_cookbook_preset(
        self,
        preset_or_id: CookbookPreset | str,
        *,
        presets: Sequence[CookbookPreset] | None = None,
        project_root: Path | str | None = None,
        selected_recipe_ids: Sequence[str] | None = None,
        license_accepted: bool = False,
        remote_code_acknowledged: bool = False,
        dry_run: bool = False,
        progress_callback: Callable[[DownloadProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> PresetProvisionResult:
        """Provision all selected recipes in a cookbook preset and save cookbook state."""
        if isinstance(preset_or_id, CookbookPreset):
            preset = preset_or_id
        else:
            available = (
                tuple(presets)
                if presets is not None
                else load_cookbook_presets(registry=self.registry)
            )
            by_id = {p.id: p for p in available}
            if preset_or_id not in by_id:
                raise KeyError(f"Unknown cookbook preset id: {preset_or_id!r}")
            preset = by_id[preset_or_id]

        target_ids = (
            tuple(selected_recipe_ids) if selected_recipe_ids is not None else preset.recipe_ids()
        )
        required = set(preset.recipe_ids())
        if not target_ids or not set(target_ids) <= required:
            raise RemakerError("Select at least one recipe belonging to the preset")
        recipes = [self.registry.get(rid) for rid in dict.fromkeys(target_ids)]

        # Enforce license gate across every recipe BEFORE downloading a single byte
        for recipe in recipes:
            self.validate_license_gate(
                recipe,
                license_accepted=license_accepted,
                remote_code_acknowledged=remote_code_acknowledged,
            )

        results: list[ProvisionResult] = []
        for recipe in recipes:
            res = self.provision_recipe(
                recipe,
                license_accepted=license_accepted,
                remote_code_acknowledged=remote_code_acknowledged,
                dry_run=dry_run,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            results.append(res)

        state_path: Path | None = None
        if (
            project_root is not None and not dry_run and set(target_ids) == required
            and all(result.status == "completed" for result in results)
        ):
            state_payload = {
                "schema_version": "1.0",
                "active_preset_id": preset.id,
                "active_preset_title": preset.title,
                "tts_recipe_id": preset.tts_recipe_id,
                "voice_design_recipe_id": preset.voice_design_recipe_id,
                "text_recipe_id": preset.text_recipe_id,
                "asr_recipe_id": preset.asr_recipe_id,
                "mastering_preset_id": preset.mastering_preset_id,
                "worker_packages": list(preset.worker_packages),
                "models_root": str(self.models_root),
                "provisioned_recipes": {res.recipe_id: res.receipt_summary() for res in results},
                "updated_at": utc_now_iso(),
            }
            state_path = save_cookbook_state(project_root, state_payload)

        return PresetProvisionResult(
            preset_id=preset.id,
            results=tuple(results),
            cookbook_state_path=state_path,
            dry_run=dry_run,
        )


# ---------------------------------------------------------------------------
# Offline loopback mock Hugging Face Hub server for deterministic tests
# ---------------------------------------------------------------------------


@dataclass
class MockHFRequest:
    """Recorded HTTP request received by :class:`LoopbackMockHFServer`."""

    method: str
    path: str
    authorization: str | None
    headers: dict[str, str] = field(default_factory=dict)


class LoopbackMockHFServer:
    """Pure-stdlib loopback-only mock Hugging Face Hub server (`127.0.0.1:0`).

    Supports tree listing, pinned file resolution, HTTP Range resume, optional
    chunk delays for deterministic cancellation tests, SHA-256 tamper injection,
    and path-traversal entry injection.
    """

    def __init__(
        self,
        repos: Mapping[str, Mapping[str, bytes]] | None = None,
        *,
        corrupt_files: Mapping[tuple[str, str], bytes] | None = None,
        extra_tree_entries: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        chunk_delay_s: float = 0.0,
        stream_chunk_bytes: int = 8192,
    ) -> None:
        self._repos: dict[str, dict[str, bytes]] = {
            repo_id: dict(files) for repo_id, files in (repos or {}).items()
        }
        self._corrupt_files: dict[tuple[str, str], bytes] = dict(corrupt_files or {})
        self._extra_tree_entries: dict[str, list[dict[str, Any]]] = {
            repo_id: [dict(e) for e in entries]
            for repo_id, entries in (extra_tree_entries or {}).items()
        }
        self._chunk_delay_s = float(chunk_delay_s)
        self._stream_chunk_bytes = max(64, int(stream_chunk_bytes))
        self._lock = threading.Lock()
        self.requests: list[MockHFRequest] = []
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("LoopbackMockHFServer has not been started")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def add_repo(self, model_id: str, files: Mapping[str, bytes]) -> None:
        with self._lock:
            self._repos[model_id] = dict(files)

    def count_resolve_requests(self) -> int:
        with self._lock:
            return sum(1 for r in self.requests if "/resolve/" in r.path)

    def _record_request(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
    ) -> None:
        with self._lock:
            self.requests.append(
                MockHFRequest(
                    method=method,
                    path=path,
                    authorization=headers.get("Authorization"),
                    headers=dict(headers),
                )
            )

    def start(self) -> LoopbackMockHFServer:
        if self._httpd is not None:
            return self
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                clean_path = urllib.parse.unquote(parsed.path)
                parent._record_request("GET", clean_path, dict(self.headers.items()))

                # Tree API: /api/models/{org}/{repo}/tree/{rev}
                tree_marker = "/tree/"
                if clean_path.startswith("/api/models/") and tree_marker in clean_path:
                    rest = clean_path[len("/api/models/") :]
                    model_id, _rev = rest.split(tree_marker, 1)
                    with parent._lock:
                        repo_files = parent._repos.get(model_id)
                        extra_entries = list(parent._extra_tree_entries.get(model_id, ()))
                    if repo_files is None:
                        self._send_json(404, {"error": f"Unknown mock repo: {model_id}"})
                        return
                    entries: list[dict[str, Any]] = []
                    for rel, content in sorted(repo_files.items()):
                        digest = sha256_bytes(content)
                        entries.append(
                            {
                                "type": "file",
                                "path": rel,
                                "size": len(content),
                                "sha256": digest,
                                "lfs": {"oid": digest, "size": len(content)},
                            }
                        )
                    entries.extend(extra_entries)
                    self._send_json(200, entries)
                    return

                # File resolve API: /{org}/{repo}/resolve/{rev}/{rel_path}
                resolve_marker = "/resolve/"
                if resolve_marker in clean_path:
                    trimmed = clean_path.lstrip("/")
                    model_id, after = trimmed.split(resolve_marker, 1)
                    if "/" not in after:
                        self._send_json(404, {"error": "Missing file path"})
                        return
                    _rev, rel_path = after.split("/", 1)
                    with parent._lock:
                        repo_files = parent._repos.get(model_id)
                        corrupted = parent._corrupt_files.get((model_id, rel_path))
                    if repo_files is None or rel_path not in repo_files:
                        self._send_json(404, {"error": f"Missing mock file {model_id}/{rel_path}"})
                        return

                    payload = corrupted if corrupted is not None else repo_files[rel_path]
                    start = 0
                    status_code = 200
                    range_hdr = self.headers.get("Range")
                    if range_hdr and range_hdr.startswith("bytes=") and range_hdr.endswith("-"):
                        try:
                            parsed_start = int(range_hdr[len("bytes=") : -1])
                            if 0 < parsed_start < len(payload):
                                start = parsed_start
                                status_code = 206
                        except ValueError:
                            start = 0

                    slice_bytes = payload[start:]
                    self.send_response(status_code)
                    if status_code == 206:
                        self.send_header(
                            "Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}"
                        )
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(slice_bytes)))
                    self.send_header("X-SHA256", hashlib.sha256(payload).hexdigest())
                    self.send_header("Connection", "close")
                    self.end_headers()

                    offset = 0
                    step = parent._stream_chunk_bytes
                    while offset < len(slice_bytes):
                        chunk = slice_bytes[offset : offset + step]
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            return
                        offset += step
                        if parent._chunk_delay_s > 0.0 and offset < len(slice_bytes):
                            time.sleep(parent._chunk_delay_s)
                    return

                self._send_json(404, {"error": f"Unhandled mock path: {clean_path}"})

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.daemon_threads = True
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name="mock-hf-server",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> LoopbackMockHFServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


__all__ = [
    "DEFAULT_HF_HUB_BASE_URL",
    "DownloadCancelledError",
    "DownloadProgress",
    "HF_TOKEN_SECRET_KEY",
    "HuggingFaceProvisioner",
    "LoopbackMockHFServer",
    "MockHFRequest",
    "PresetProvisionResult",
    "ProvisionResult",
    "ProvisionedFileRecord",
    "default_models_root",
    "load_cookbook_state",
    "save_cookbook_state",
]
