"""Safe extraction for untrusted ZIP and TAR archives."""

from __future__ import annotations

import re
import stat
import tarfile
import zipfile
from pathlib import Path, PureWindowsPath

from wow_voice_remaker.domain import ArchiveSecurityError
from wow_voice_remaker.security.paths import is_link, portable_name

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_STREAM_CHUNK_SIZE = 64 * 1024


def _validate_limits(max_files: int, max_uncompressed_bytes: int) -> None:
    if max_files < 1:
        raise ValueError(f"max_files must be >= 1, got {max_files}")
    if max_uncompressed_bytes < 0:
        raise ValueError(f"max_uncompressed_bytes must be >= 0, got {max_uncompressed_bytes}")


def _validate_member_path(
    raw_name: str,
    dest_root: Path,
    *,
    is_dir: bool,
) -> Path:
    """Validate an archive member path against traversal, absolute, and drive-escape vectors."""
    if not raw_name:
        raise ArchiveSecurityError("Archive member has an empty path")
    if "\x00" in raw_name:
        raise ArchiveSecurityError(f"Archive member contains null byte: {raw_name!r}")
    if raw_name.startswith(("/", "\\")):
        raise ArchiveSecurityError(f"Absolute archive member path rejected: {raw_name!r}")
    if _WIN_DRIVE_RE.match(raw_name) or PureWindowsPath(raw_name).drive:
        raise ArchiveSecurityError(f"Windows drive/UNC archive member path rejected: {raw_name!r}")

    parts = re.split(r"[/\\]", raw_name)
    clean_parts: list[str] = []
    for part in parts:
        if part == "..":
            raise ArchiveSecurityError(f"Path traversal '..' rejected in archive: {raw_name!r}")
        if part in ("", "."):
            continue
        if not portable_name(part):
            raise ArchiveSecurityError(f"Nonportable archive member name: {raw_name!r}")
        clean_parts.append(part)

    if not clean_parts:
        if is_dir:
            return dest_root
        raise ArchiveSecurityError(f"Archive file path resolves to root directory: {raw_name!r}")

    target = dest_root.joinpath(*clean_parts)
    resolved = target.resolve(strict=False)
    if not resolved.is_relative_to(dest_root):
        raise ArchiveSecurityError(f"Archive member escapes destination root: {raw_name!r}")
    if not is_dir and resolved == dest_root:
        raise ArchiveSecurityError(f"Archive file resolves to destination root: {raw_name!r}")

    return target


def _assert_no_symlink_ancestors(target: Path, dest_root: Path) -> None:
    """Ensure no existing path component between dest_root and target is a symlink."""
    rel = target.relative_to(dest_root)
    cursor = dest_root
    for part in rel.parts:
        cursor = cursor / part
        if is_link(cursor):
            raise ArchiveSecurityError(
                f"Refusing to traverse symlink inside destination directory: {cursor}"
            )


def _reserve_member(
    target: Path,
    root: Path,
    is_dir: bool,
    planned: dict[str, tuple[Path, bool]],
) -> None:
    """Reject collisions for the entire archive before opening any output files."""
    _assert_no_symlink_ancestors(target, root)
    relative = target.relative_to(root)
    current = root
    for part in relative.parts:
        current /= part
        directory = current != target or is_dir
        key = current.relative_to(root).as_posix().casefold()
        existing = planned.get(key)
        if existing is not None and (not directory or existing != (current, True)):
            raise ArchiveSecurityError(f"Conflicting archive member: {relative}")
        if current.exists() and not (directory and current.is_dir()):
            raise ArchiveSecurityError(f"Refusing to overwrite an existing path: {relative}")
        planned[key] = (current, directory)


def _check_zip_member_type(info: zipfile.ZipInfo) -> None:
    """Reject Unix symlinks and special device nodes encoded in ZIP external attributes."""
    unix_mode = info.external_attr >> 16
    if unix_mode == 0:
        return
    if stat.S_ISLNK(unix_mode):
        raise ArchiveSecurityError(f"Symlink entry rejected in ZIP archive: {info.filename!r}")
    if (
        stat.S_ISFIFO(unix_mode)
        or stat.S_ISCHR(unix_mode)
        or stat.S_ISBLK(unix_mode)
        or stat.S_ISSOCK(unix_mode)
    ):
        raise ArchiveSecurityError(
            f"Special file entry rejected in ZIP archive: {info.filename!r}"
        )


def _cleanup_created_files(created_files: list[Path]) -> None:
    for path in reversed(created_files):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def extract_zip_safely(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 5000,
    max_uncompressed_bytes: int = 256 * 1024 * 1024,
) -> list[Path]:
    """Safely extract a ZIP archive into dest_dir with strict traversal, link, and bomb checks."""
    _validate_limits(max_files, max_uncompressed_bytes)
    archive = Path(archive_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()

    try:
        zf = zipfile.ZipFile(archive, mode="r")
    except zipfile.BadZipFile as exc:
        raise ArchiveSecurityError(f"Invalid or corrupted ZIP archive: {archive}") from exc

    with zf:
        infos = zf.infolist()
        validated_plan: list[tuple[zipfile.ZipInfo, Path, bool]] = []
        file_count = 0
        dir_count = 0
        declared_bytes = 0
        max_dirs = max_files * 4 + 100
        planned: dict[str, tuple[Path, bool]] = {}

        for info in infos:
            _check_zip_member_type(info)
            is_dir = info.is_dir()
            target = _validate_member_path(info.filename, dest_root, is_dir=is_dir)

            if is_dir:
                dir_count += 1
                if dir_count > max_dirs:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum directory count ({max_dirs})"
                    )
            else:
                file_count += 1
                if file_count > max_files:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum file count ({max_files})"
                    )
                if info.file_size < 0:
                    raise ArchiveSecurityError(
                        f"Archive member has negative declared size: {info.filename!r}"
                    )
                declared_bytes += info.file_size
                if declared_bytes > max_uncompressed_bytes:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum uncompressed size ({max_uncompressed_bytes} B)"
                    )

            _reserve_member(target, dest_root, is_dir, planned)
            validated_plan.append((info, target, is_dir))

        extracted_files: list[Path] = []
        actual_bytes = 0

        try:
            for info, target, is_dir in validated_plan:
                if target != dest_root:
                    _assert_no_symlink_ancestors(target, dest_root)
                if is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                _assert_no_symlink_ancestors(target, dest_root)

                with zf.open(info, mode="r") as src, target.open("xb") as dst:
                    extracted_files.append(target)
                    while chunk := src.read(_STREAM_CHUNK_SIZE):
                        actual_bytes += len(chunk)
                        if actual_bytes > max_uncompressed_bytes:
                            raise ArchiveSecurityError(
                                "Archive stream exceeded maximum uncompressed size "
                                f"({max_uncompressed_bytes} B)"
                            )
                        dst.write(chunk)
        except (tarfile.TarError, zipfile.BadZipFile, EOFError) as exc:
            _cleanup_created_files(extracted_files)
            raise ArchiveSecurityError("Archive content is truncated or corrupt") from exc
        except BaseException:
            _cleanup_created_files(extracted_files)
            raise

    return extracted_files


def extract_tar_safely(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 5000,
    max_uncompressed_bytes: int = 256 * 1024 * 1024,
) -> list[Path]:
    """Safely extract a TAR archive into dest_dir with strict traversal, link, and bomb checks."""
    _validate_limits(max_files, max_uncompressed_bytes)
    archive = Path(archive_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()

    try:
        tf = tarfile.open(archive, mode="r:*")
    except tarfile.TarError as exc:
        raise ArchiveSecurityError(f"Invalid or corrupted TAR archive: {archive}") from exc

    with tf:
        validated_plan: list[tuple[tarfile.TarInfo, Path, bool]] = []
        file_count = 0
        dir_count = 0
        declared_bytes = 0
        max_dirs = max_files * 4 + 100
        planned: dict[str, tuple[Path, bool]] = {}

        for member in tf:
            if member.issym():
                raise ArchiveSecurityError(
                    f"Symlink entry rejected in TAR archive: {member.name!r}"
                )
            if member.islnk():
                raise ArchiveSecurityError(
                    f"Hardlink entry rejected in TAR archive: {member.name!r}"
                )
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ArchiveSecurityError(
                    f"Special device/FIFO entry rejected in TAR archive: {member.name!r}"
                )
            if not (member.isdir() or member.isfile()):
                raise ArchiveSecurityError(
                    f"Unsupported TAR entry type rejected: {member.name!r}"
                )

            is_dir = member.isdir()
            target = _validate_member_path(member.name, dest_root, is_dir=is_dir)

            if is_dir:
                dir_count += 1
                if dir_count > max_dirs:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum directory count ({max_dirs})"
                    )
            else:
                file_count += 1
                if file_count > max_files:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum file count ({max_files})"
                    )
                if member.size < 0:
                    raise ArchiveSecurityError(
                        f"Archive member has negative declared size: {member.name!r}"
                    )
                declared_bytes += member.size
                if declared_bytes > max_uncompressed_bytes:
                    raise ArchiveSecurityError(
                        f"Archive exceeds maximum uncompressed size ({max_uncompressed_bytes} B)"
                    )

            _reserve_member(target, dest_root, is_dir, planned)
            validated_plan.append((member, target, is_dir))

        extracted_files: list[Path] = []
        actual_bytes = 0

        try:
            for member, target, is_dir in validated_plan:
                if target != dest_root:
                    _assert_no_symlink_ancestors(target, dest_root)
                if is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                _assert_no_symlink_ancestors(target, dest_root)

                src = tf.extractfile(member)
                if src is None:
                    raise ArchiveSecurityError(
                        f"Unable to read regular TAR member stream: {member.name!r}"
                    )
                with src, target.open("xb") as dst:
                    extracted_files.append(target)
                    while chunk := src.read(_STREAM_CHUNK_SIZE):
                        actual_bytes += len(chunk)
                        if actual_bytes > max_uncompressed_bytes:
                            raise ArchiveSecurityError(
                                "Archive stream exceeded maximum uncompressed size "
                                f"({max_uncompressed_bytes} B)"
                            )
                        dst.write(chunk)
        except (tarfile.TarError, zipfile.BadZipFile, EOFError) as exc:
            _cleanup_created_files(extracted_files)
            raise ArchiveSecurityError("Archive content is truncated or corrupt") from exc
        except BaseException:
            _cleanup_created_files(extracted_files)
            raise

    return extracted_files


__all__ = ["extract_tar_safely", "extract_zip_safely"]
