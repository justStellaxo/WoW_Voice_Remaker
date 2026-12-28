"""Content-addressed SHA-256 artifact store with atomic writes and verification."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from wow_voice_remaker.domain import SecurityError, sha256_bytes, sha256_file
from wow_voice_remaker.security.paths import is_link, portable_name

VALID_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {"masters", "delivery", "references", "cache", "raw"}
)

_EXT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,15}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    """Result metadata returned when storing a content-addressed artifact."""

    kind: str
    rel_path: str
    abs_path: Path
    sha256: str
    byte_size: int
    ext: str
    deduplicated: bool = False


def _fsync_directory(dir_path: Path) -> None:
    """Best-effort fsync on a directory for crash-safe atomic renames on POSIX."""
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class ArtifactStore:
    """Content-addressed SHA-256 artifact store rooted at a workspace data directory."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir).resolve()

    @staticmethod
    def _validate_kind(kind: str) -> str:
        if kind not in VALID_ARTIFACT_KINDS:
            valid = ", ".join(sorted(VALID_ARTIFACT_KINDS))
            raise ValueError(f"Unsupported artifact kind {kind!r}; expected one of: {valid}")
        return kind

    @staticmethod
    def _normalize_ext(ext: str) -> str:
        if "\x00" in ext or "/" in ext or "\\" in ext or ".." in ext:
            raise SecurityError(f"Unsafe artifact extension: {ext!r}")
        cleaned = ext.strip().lstrip(".").lower()
        if not cleaned or not _EXT_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid artifact extension: {ext!r}")
        return cleaned

    def store_bytes(self, kind: str, data: bytes, ext: str) -> StoredArtifact:
        """Atomically store bytes under <kind>/<sha[:2]>/<sha>.<ext>."""
        valid_kind = self._validate_kind(kind)
        norm_ext = self._normalize_ext(ext)
        digest = sha256_bytes(data)
        byte_size = len(data)

        shard_dir = self.resolve_path(f"{valid_kind}/{digest[:2]}")
        shard_dir.mkdir(parents=True, exist_ok=True)
        rel_path = f"{valid_kind}/{digest[:2]}/{digest}.{norm_ext}"
        final_path = self.resolve_path(rel_path)

        if (
            final_path.is_file()
            and final_path.stat().st_size == byte_size
            and sha256_file(final_path) == digest
        ):
            return StoredArtifact(
                kind=valid_kind,
                rel_path=rel_path,
                abs_path=final_path,
                sha256=digest,
                byte_size=byte_size,
                ext=norm_ext,
                deduplicated=True,
            )

        tmp_path = shard_dir / f".tmp-{uuid.uuid4().hex}"
        try:
            with tmp_path.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, final_path)
            _fsync_directory(shard_dir)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return StoredArtifact(
            kind=valid_kind,
            rel_path=rel_path,
            abs_path=final_path,
            sha256=digest,
            byte_size=byte_size,
            ext=norm_ext,
            deduplicated=False,
        )

    def store_file(
        self,
        kind: str,
        src_path: Path,
        ext: str | None = None,
        *,
        expected_sha256: str | None = None,
    ) -> StoredArtifact:
        """Atomically stream-copy and SHA-256 hash a file into the content-addressed store."""
        valid_kind = self._validate_kind(kind)
        source = Path(src_path)
        if not source.is_file():
            raise FileNotFoundError(f"Source artifact file not found: {source}")

        raw_ext = ext if ext is not None else source.suffix
        norm_ext = self._normalize_ext(raw_ext)

        kind_dir = self.resolve_path(valid_kind)
        kind_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = kind_dir / f".tmp-{uuid.uuid4().hex}"

        hasher = hashlib.sha256()
        byte_size = 0
        try:
            with source.open("rb") as src_handle, tmp_path.open("xb") as dst_handle:
                while chunk := src_handle.read(_CHUNK_SIZE):
                    hasher.update(chunk)
                    dst_handle.write(chunk)
                    byte_size += len(chunk)
                dst_handle.flush()
                os.fsync(dst_handle.fileno())

            digest = hasher.hexdigest()
            if expected_sha256 is not None and digest != expected_sha256.lower():
                raise SecurityError("Source file changed before its snapshot could be stored")
            shard_dir = self.resolve_path(f"{valid_kind}/{digest[:2]}")
            shard_dir.mkdir(parents=True, exist_ok=True)
            rel_path = f"{valid_kind}/{digest[:2]}/{digest}.{norm_ext}"
            final_path = self.resolve_path(rel_path)

            if (
                final_path.is_file()
                and final_path.stat().st_size == byte_size
                and sha256_file(final_path) == digest
            ):
                tmp_path.unlink(missing_ok=True)
                return StoredArtifact(
                    kind=valid_kind,
                    rel_path=rel_path,
                    abs_path=final_path,
                    sha256=digest,
                    byte_size=byte_size,
                    ext=norm_ext,
                    deduplicated=True,
                )

            os.replace(tmp_path, final_path)
            _fsync_directory(shard_dir)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        return StoredArtifact(
            kind=valid_kind,
            rel_path=rel_path,
            abs_path=final_path,
            sha256=digest,
            byte_size=byte_size,
            ext=norm_ext,
            deduplicated=False,
        )

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a store-relative path and reject any attempt to escape data_dir."""
        if not rel_path or not isinstance(rel_path, str):
            raise SecurityError("Artifact relative path must be a non-empty string")
        if "\x00" in rel_path:
            raise SecurityError("Artifact path contains null byte")
        if rel_path.startswith(("/", "\\")) or _WIN_DRIVE_RE.match(rel_path):
            raise SecurityError(f"Absolute or drive-qualified path rejected: {rel_path!r}")
        if PureWindowsPath(rel_path).drive:
            raise SecurityError(f"Windows drive/UNC path rejected: {rel_path!r}")

        parts = re.split(r"[/\\]", rel_path)
        clean_parts: list[str] = []
        for part in parts:
            if part == "..":
                raise SecurityError(f"Path traversal rejected: {rel_path!r}")
            if part in ("", "."):
                continue
            if not portable_name(part):
                raise SecurityError(f"Nonportable artifact path rejected: {rel_path!r}")
            clean_parts.append(part)
            if is_link(self.data_dir.joinpath(*clean_parts)):
                raise SecurityError(f"Linked artifact path rejected: {rel_path!r}")

        if not clean_parts:
            raise SecurityError(f"Artifact path resolves to store root: {rel_path!r}")

        candidate = self.data_dir.joinpath(*clean_parts)
        resolved = candidate.resolve(strict=False)
        if resolved == self.data_dir or not resolved.is_relative_to(self.data_dir):
            raise SecurityError(f"Artifact path escapes data_dir: {rel_path!r}")

        return resolved

    def verify(self, rel_path: str, expected_sha256: str) -> bool:
        """Verify that rel_path exists inside data_dir and matches expected SHA-256."""
        target = self.resolve_path(rel_path)
        if not target.is_file():
            return False
        actual = sha256_file(target)
        return actual.lower() == expected_sha256.strip().lower()

    def cleanup_orphans(self, kind: str, referenced_rel_paths: set[str]) -> list[str]:
        """Remove unreferenced files and leftover .tmp-* files within one artifact kind."""
        valid_kind = self._validate_kind(kind)
        kind_dir = self.resolve_path(valid_kind)
        if not kind_dir.exists():
            return []

        normalized_refs: set[str] = set()
        for ref in referenced_rel_paths:
            if not ref:
                continue
            norm = ref.replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            normalized_refs.add(norm)
        removed: list[str] = []

        # The store owns only its sharded digests and temporary files.
        # Imported references and notes can live alongside them.
        folders = [kind_dir]
        folders.extend(
            path for path in kind_dir.iterdir()
            if re.fullmatch(r"[a-f0-9]{2}", path.name) and not is_link(path) and path.is_dir()
        )
        for folder in folders:
            for path in folder.iterdir():
                if is_link(path) or not path.is_file():
                    continue
                rel = path.relative_to(self.data_dir).as_posix()
                digest, _, ext = path.name.partition(".")
                owned = (
                    folder != kind_dir and digest.startswith(folder.name)
                    and re.fullmatch(r"[a-f0-9]{64}", digest) and _EXT_RE.fullmatch(ext)
                )
                if path.name.startswith(".tmp-") or (owned and rel not in normalized_refs):
                    path.unlink(missing_ok=True)
                    removed.append(rel)
            if folder != kind_dir:
                try:
                    folder.rmdir()
                except OSError:
                    pass

        removed.sort()
        return removed


__all__ = ["ArtifactStore", "StoredArtifact", "VALID_ARTIFACT_KINDS"]
