"""Deterministic ZIP packager and backup-safe atomic WoW AddOns installer."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import (
    ExportValidationError,
    SecurityError,
    sha256_file,
    utc_now_iso,
)
from wow_voice_remaker.export.base import InstallReceipt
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
    """Validate a staged module and write an atomic, deterministic release ZIP archive."""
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

    module_name = staging_root.name
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.parent / f".tmp-{uuid.uuid4().hex}-{out_zip.name}"

    file_entries: list[tuple[str, Path]] = []
    for path in staging_root.rglob("*"):
        if path.is_symlink():
            raise ExportValidationError(
                f"Refusing to package symlink inside staging tree: {path}",
                error_codes=("VAL_PATH_ESCAPE",),
            )
        if path.is_file():
            rel = path.relative_to(staging_root).as_posix()
            file_entries.append((f"{module_name}/{rel}", path))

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

    return out_zip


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
    """Validate staging, back up existing addon outside AddOns, swap in place, write receipt."""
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

    manifest_data = _read_staging_manifest(staging_root)
    manifest_sha = sha256_file(staging_root / "generated" / "manifest.json")
    module_name = str(manifest_data.get("module_name") or staging_root.name).strip()
    adapter_id = str(manifest_data.get("adapter_id") or "unknown").strip()
    resolved_build_id = build_id or (
        str(manifest_data["build_id"]) if manifest_data.get("build_id") else None
    )

    if not module_name or "/" in module_name or "\\" in module_name or module_name in (".", ".."):
        raise SecurityError(f"Unsafe addon module name: {module_name!r}")

    if build_id is not None and build_id != manifest_data.get("build_id"):
        raise ExportValidationError(
            "Staging manifest belongs to a different build",
            error_codes=("VAL_MANIFEST_MISMATCH",),
        )

    addons_root.mkdir(parents=True, exist_ok=True)
    backup_dir_root.mkdir(parents=True, exist_ok=True)
    receipt_dir_root.mkdir(parents=True, exist_ok=True)

    target_dir = addons_root / module_name
    backup_path: Path | None = None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    # Keep the original in place until the replacement and receipt are ready.
    has_link = target_dir.is_symlink()
    if has_link or target_dir.exists():
        if not has_link and not target_dir.is_dir():
            raise SecurityError("An existing addon target must be a directory or link")
        suffix = "-symlink.json" if has_link else ""
        backup_path = backup_dir_root / f"{module_name}-{stamp}-{uuid.uuid4().hex[:8]}{suffix}"

    receipt_id = f"rcpt-{uuid.uuid4().hex[:12]}"
    installed_at = utc_now_iso()
    receipt_path = receipt_dir_root / f"install-{module_name}-{receipt_id}.json"

    receipt = InstallReceipt(
        receipt_id=receipt_id,
        build_id=resolved_build_id,
        adapter_id=adapter_id,
        module_name=module_name,
        installed_path=str(target_dir),
        addons_dir=str(addons_root),
        backup_path=str(backup_path) if backup_path is not None else None,
        receipt_path=str(receipt_path),
        manifest_sha256=manifest_sha,
        file_count=report.checked_files,
        total_bytes=report.total_bytes,
        use_symlink=bool(use_symlink),
        installed_at=installed_at,
    )

    tmp_receipt = receipt_dir_root / f".tmp-{uuid.uuid4().hex}.json"
    try:
        tmp_receipt.write_text(
            json.dumps(receipt.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with tempfile.TemporaryDirectory(prefix=".wvr-install-", dir=addons_root) as work:
            prepared = Path(work) / module_name
            previous = Path(work) / "previous"
            if use_symlink:
                os.symlink(staging_root, prepared, target_is_directory=True)
            else:
                shutil.copytree(staging_root, prepared, symlinks=True)

            if backup_path is not None:
                if has_link:
                    backup_path.write_text(
                        json.dumps(
                            {
                                "previous_symlink_target": os.readlink(target_dir),
                                "backed_up_at": utc_now_iso(),
                            },
                            indent=2,
                        ) + "\n",
                        encoding="utf-8",
                    )
                else:
                    # Backups may live on a different volume. Preserve any nested links.
                    shutil.copytree(target_dir, backup_path, symlinks=True)
                os.replace(target_dir, previous)
            try:
                os.replace(prepared, target_dir)
                try:
                    os.replace(tmp_receipt, receipt_path)
                except BaseException:
                    os.replace(target_dir, prepared)
                    raise
            except BaseException:
                if backup_path is not None:
                    os.replace(previous, target_dir)
                raise
            _fsync_dir(addons_root)
            _fsync_dir(receipt_dir_root)
    finally:
        tmp_receipt.unlink(missing_ok=True)

    if not use_symlink and not keep_staging:
        shutil.rmtree(staging_root)
    return receipt


__all__ = ["install_addon_module", "package_export_zip"]
