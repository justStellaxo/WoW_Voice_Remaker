"""Deterministic ZIP packager and backup-safe atomic WoW AddOns installer."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import (
    ExportValidationError,
    SecurityError,
    utc_now_iso,
)
from wow_voice_remaker.export.base import InstallReceipt
from wow_voice_remaker.export.split import (
    is_related_module,
    manifest_part,
    module_dirs,
    pack_module_name,
    staged_digest,
)
from wow_voice_remaker.export.validator import StagingValidator

_DETERMINISTIC_ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def _fsync_dir(path: Path) -> None:
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _assert_outside_addons_dir(candidate: Path, addons_root: Path, *, label: str) -> None:
    resolved = candidate.resolve(strict=False)
    if resolved == addons_root or resolved.is_relative_to(addons_root):
        raise SecurityError(
            f"{label} ({resolved}) must be located outside Interface/AddOns ({addons_root})"
        )


def _read_staging_manifest(staging_root: Path) -> dict[str, Any]:
    manifest_path = staging_root / "generated" / "manifest.json"
    if not manifest_path.is_file():
        raise ExportValidationError(
            f"Staged manifest missing: {manifest_path}",
            error_codes=("VAL_MISSING_REQUIRED_FILE",),
        )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ExportValidationError(
            f"Invalid manifest JSON in {manifest_path}",
            error_codes=("VAL_MISSING_DISCLOSURE",),
        )
    return data


def package_export_zip(
    staging_dir: Path | str,
    out_zip_path: Path | str,
    *,
    validator: StagingValidator | None = None,
    max_package_bytes: int | None = None,
    validate: bool = True,
) -> Path:
    """Validate a staged build and write deterministic release ZIP archives atomically.

    A divided build becomes a folder named like `out_zip_path` without `.zip`, with one
    archive per module, so each stays within the chosen limit. Returns the file or folder.
    """
    staging_root = Path(staging_dir).resolve()
    out_zip = Path(out_zip_path).resolve()
    if out_zip.is_relative_to(staging_root) or Path(out_zip_path).is_symlink():
        raise SecurityError("ZIP output must be a regular path outside the staging directory")

    if validate:
        active_validator = validator or StagingValidator(max_package_bytes=max_package_bytes)
        report = active_validator.validate(staging_root, max_package_bytes=max_package_bytes)
        if not report.passed:
            raise ExportValidationError(
                f"Cannot package invalid staging build ({staging_root}): "
                f"{', '.join(report.error_codes)}",
                error_codes=report.error_codes,
            )

    modules = module_dirs(staging_root)
    if modules == (staging_root,):
        write_addons_zip((staging_root,), out_zip)
        return out_zip

    out_dir = out_zip.with_suffix("") if out_zip.suffix.lower() == ".zip" else out_zip
    if out_dir.is_relative_to(staging_root) or staging_root.is_relative_to(out_dir):
        raise SecurityError("ZIP output must be outside the staging directory")
    names = {f"{module.name}.zip" for module in modules}
    if out_dir.exists() and (
        not out_dir.is_dir() or {entry.name for entry in out_dir.iterdir()} - names
    ):
        raise ExportValidationError(
            f"{out_dir} already holds other files. Choose a new name for the package.",
            error_codes=("VAL_BUILD_EXISTS",),
        )
    for module in modules:
        write_addons_zip((module,), out_dir / f"{module.name}.zip")
    return out_dir


def write_addons_zip(
    folders: Sequence[Path], out_zip: Path, *, extra_files: Sequence[Path] = ()
) -> None:
    """Write addon folders, and files next to them, into one deterministic archive."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.parent / f".tmp-{uuid.uuid4().hex}-{out_zip.name}"

    file_entries: list[tuple[str, Path]] = [(path.name, path) for path in extra_files]
    for folder, path in ((f, path) for f in folders for path in f.rglob("*")):
        if path.is_symlink():
            raise ExportValidationError(
                f"Refusing to package symlink inside staging tree: {path}",
                error_codes=("VAL_PATH_ESCAPE",),
            )
        if path.is_file():
            rel = path.relative_to(folder).as_posix()
            file_entries.append((f"{folder.name}/{rel}", path))

    file_entries.sort(key=lambda item: item[0])

    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, file_path in file_entries:
                info = zipfile.ZipInfo(filename=arcname, date_time=_DETERMINISTIC_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                zf.writestr(info, file_path.read_bytes())

        with tmp_zip.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_zip, out_zip)
        _fsync_dir(out_zip.parent)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise


def install_addon_module(
    staging_dir: Path | str,
    addons_dir: Path | str,
    backup_root: Path | str,
    receipt_dir: Path | str,
    *,
    validator: StagingValidator | None = None,
    max_package_bytes: int | None = None,
    use_symlink: bool = False,
    build_id: str | None = None,
    keep_staging: bool = False,
) -> InstallReceipt:
    """Validate staging, back up existing addon outside AddOns, swap in place, write receipt.

    All modules of a divided build are swapped together. Modules left from an earlier build
    of the same pack move to the backup too, or the player would keep using their lines.
    """
    staging_root = Path(staging_dir).resolve()
    addons_root = Path(addons_dir).resolve()
    backup_dir_root = Path(backup_root).resolve()
    receipt_dir_root = Path(receipt_dir).resolve()

    # 1. Enforce backup & receipt directories live outside Interface/AddOns
    _assert_outside_addons_dir(backup_dir_root, addons_root, label="backup_root")
    _assert_outside_addons_dir(receipt_dir_root, addons_root, label="receipt_dir")
    _assert_outside_addons_dir(staging_root, addons_root, label="staging_dir")
    destinations = (addons_root, backup_dir_root, receipt_dir_root)
    if any(p.is_relative_to(staging_root) for p in destinations):
        raise SecurityError("Installation destinations must not be inside the staging directory")
    if Path(staging_dir).is_symlink():
        raise SecurityError("Refusing to move a linked staging directory")

    # 2. Strictly validate staging directory BEFORE touching live AddOns or creating backups
    active_validator = validator or StagingValidator(max_package_bytes=max_package_bytes)
    report = active_validator.validate(staging_root, max_package_bytes=max_package_bytes)
    if not report.passed:
        raise ExportValidationError(
            f"Refusing to install invalid staging build ({staging_root}): "
            f"{', '.join(report.error_codes)}",
            error_codes=report.error_codes,
        )

    modules = module_dirs(staging_root)
    manifests = [_read_staging_manifest(module) for module in modules]
    manifest_data = manifests[0]
    if modules == (staging_root,) and manifest_part(manifest_data) is not None:
        raise ExportValidationError(
            "This is one module of a divided build. Install the complete build folder.",
            error_codes=("VAL_INCOMPLETE_BUILD",),
        )
    names = [str(manifest["module_name"]) for manifest in manifests]
    for name in names:
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise SecurityError(f"Unsafe addon module name: {name!r}")

    if build_id is not None and build_id != manifest_data.get("build_id"):
        raise ExportValidationError(
            "Staging manifest belongs to a different build",
            error_codes=("VAL_MANIFEST_MISMATCH",),
        )

    addons_root.mkdir(parents=True, exist_ok=True)
    backup_dir_root.mkdir(parents=True, exist_ok=True)
    receipt_dir_root.mkdir(parents=True, exist_ok=True)

    # Keep the originals in place until the replacement and receipt are ready.
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    token = uuid.uuid4().hex[:8]
    backups: dict[Path, Path] = {}
    for target in sorted(addons_root.iterdir(), key=lambda path: path.name):
        if not is_related_module(target.name, names[0]):
            continue
        has_link = target.is_symlink()
        if not has_link and not target.is_dir():
            raise SecurityError("An existing addon target must be a directory or link")
        suffix = "-symlink.json" if has_link else ""
        backups[target] = backup_dir_root / f"{target.name}-{stamp}-{token}{suffix}"

    pack_name = pack_module_name(names[0])
    receipt_id = f"rcpt-{uuid.uuid4().hex[:12]}"
    receipt_path = receipt_dir_root / f"install-{pack_name}-{receipt_id}.json"
    targets = [addons_root / name for name in names]
    main_backup = backups.get(targets[0]) or next(iter(backups.values()), None)

    receipt = InstallReceipt(
        receipt_id=receipt_id,
        build_id=str(manifest_data["build_id"]),
        adapter_id=str(manifest_data["adapter_id"]),
        module_name=pack_name,
        installed_path=str(targets[0]),
        addons_dir=str(addons_root),
        backup_path=str(main_backup) if main_backup is not None else None,
        receipt_path=str(receipt_path),
        manifest_sha256=staged_digest(staging_root),
        file_count=report.checked_files,
        total_bytes=report.total_bytes,
        use_symlink=bool(use_symlink),
        installed_at=utc_now_iso(),
        installed_paths=tuple(str(target) for target in targets),
        backup_paths=tuple(str(backup) for backup in backups.values()),
    )

    tmp_receipt = receipt_dir_root / f".tmp-{uuid.uuid4().hex}.json"
    try:
        tmp_receipt.write_text(
            json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with tempfile.TemporaryDirectory(prefix=".wvr-install-", dir=addons_root) as work:
            prepared, previous = Path(work) / "new", Path(work) / "previous"
            prepared.mkdir()
            previous.mkdir()
            for module, name in zip(modules, names, strict=True):
                if use_symlink:
                    os.symlink(module, prepared / name, target_is_directory=True)
                else:
                    shutil.copytree(module, prepared / name, symlinks=True)
            for target, backup in backups.items():
                if target.is_symlink():
                    backup.write_text(
                        json.dumps(
                            {
                                "previous_symlink_target": os.readlink(target),
                                "backed_up_at": utc_now_iso(),
                            },
                            indent=2,
                        ) + "\n",
                        encoding="utf-8",
                    )
                else:
                    # Backups may live on a different volume. Preserve any nested links.
                    shutil.copytree(target, backup, symlinks=True)

            moves = [(target, previous / target.name) for target in backups]
            moves += [(prepared / target.name, target) for target in targets]
            moves.append((tmp_receipt, receipt_path))
            done: list[tuple[Path, Path]] = []
            try:
                for source, destination in moves:
                    os.replace(source, destination)
                    done.append((source, destination))
            except BaseException:
                for source, destination in reversed(done):
                    os.replace(destination, source)
                raise
            _fsync_dir(addons_root)
            _fsync_dir(receipt_dir_root)
    finally:
        tmp_receipt.unlink(missing_ok=True)

    if not use_symlink and not keep_staging:
        shutil.rmtree(staging_root)
    return receipt


__all__ = ["install_addon_module", "package_export_zip", "write_addons_zip"]
