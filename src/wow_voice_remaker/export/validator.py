"""Validate a staged module, its player interface, audio and provenance."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

from wow_voice_remaker.audio.mastering import (
    AudioProbeInfo,
    FFmpegTools,
    probe_audio,
    verify_decode_back,
)
from wow_voice_remaker.config import cpu_worker_count
from wow_voice_remaker.corpus.lua_parser import LuaParseError, parse_lua_assignments
from wow_voice_remaker.domain import (
    AudioMasteringError,
    RecipeValidationError,
    sha256_file,
    strict_json_loads,
    utc_now_iso,
)
from wow_voice_remaker.export.base import ValidationIssue, ValidationReport
from wow_voice_remaker.export.lua_writer import (
    check_lua_syntax_sanity,
    find_duplicate_lua_table_keys,
)
from wow_voice_remaker.export.manifest import (
    MANIFEST_SCHEMA_VERSION,
    validate_manifest_disclosures,
)
from wow_voice_remaker.export.manifest_checks import LookupEntries, check_coverage, check_provenance
from wow_voice_remaker.export.player import MODULE_FILE
from wow_voice_remaker.export.player_checks import (
    VAL_AUDIO_FORMAT_MISMATCH,
    VAL_IMPLAUSIBLE_DURATION,
    VAL_PLAYER_CONTRACT,
    validate_player_files,
)
from wow_voice_remaker.export.split import (
    check_module_set,
    manifest_part,
    module_dirs,
    part_spec,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry

# Standardized staging validation error codes
VAL_MISSING_REQUIRED_FILE = "VAL_MISSING_REQUIRED_FILE"
VAL_MISSING_AUDIO_FILE = "VAL_MISSING_AUDIO_FILE"
VAL_DUPLICATE_LOOKUP_KEY = "VAL_DUPLICATE_LOOKUP_KEY"
VAL_AUDIO_DECODE_FAILED = "VAL_AUDIO_DECODE_FAILED"
VAL_CASE_PATH_COLLISION = "VAL_CASE_PATH_COLLISION"
VAL_PATH_ESCAPE = "VAL_PATH_ESCAPE"
VAL_SIZE_LIMIT_EXCEEDED = "VAL_SIZE_LIMIT_EXCEEDED"
VAL_MISSING_DISCLOSURE = "VAL_MISSING_DISCLOSURE"
VAL_LUA_SYNTAX_ERROR = "VAL_LUA_SYNTAX_ERROR"
VAL_MANIFEST_MISMATCH = "VAL_MANIFEST_MISMATCH"

_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".ogg", ".wav", ".flac"})
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")

DEFAULT_MIN_DURATION_S = 0.05
DEFAULT_MAX_DURATION_S = 300.0
DEFAULT_MAX_PACKAGE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB default safety cap


def _is_escaping_rel_path(raw_path: str, staging_root: Path) -> bool:
    """Return True if a relative path string attempts directory traversal or root escape."""
    if not raw_path or "\x00" in raw_path:
        return True
    if raw_path.startswith(("/", "\\")):
        return True
    if _WIN_DRIVE_RE.match(raw_path) or PureWindowsPath(raw_path).drive:
        return True

    parts = re.split(r"[/\\]", raw_path)
    clean_parts: list[str] = []
    for part in parts:
        if part == "..":
            return True
        if part in ("", "."):
            continue
        if _WIN_DRIVE_RE.match(part):
            return True
        clean_parts.append(part)

    if not clean_parts:
        return True

    candidate = staging_root.joinpath(*clean_parts)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return True
    return resolved == staging_root or not resolved.is_relative_to(staging_root)


def _normalize_rel_posix(raw_path: str) -> str:
    return raw_path.replace("\\", "/").lstrip("./")


def _extract_lookup_entries(parsed_lua: Mapping[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Extract `(category, lookup_key, entry_dict)` tuples from parsed `lookup-data.lua`."""
    extracted: list[tuple[str, str, dict[str, Any]]] = []
    for top_val in parsed_lua.values():
        if not isinstance(top_val, Mapping):
            continue
        for category in ("quests", "gossip"):
            bucket = top_val.get(category)
            if not isinstance(bucket, Mapping):
                continue
            for key, entry in bucket.items():
                if isinstance(entry, Mapping):
                    extracted.append((category, str(key), dict(entry)))
    return extracted


def _extract_sound_lengths(parsed_lua: Mapping[str, Any]) -> dict[str, Any]:
    """Extract `{sound_id: duration_value}` mapping from parsed `sound-length-data.lua`."""
    lengths: dict[str, Any] = {}
    for top_val in parsed_lua.values():
        if isinstance(top_val, Mapping):
            for key, val in top_val.items():
                lengths[str(key)] = val
    return lengths


def _validate_inventory(
    manifest: Mapping[str, Any],
    root: Path,
    staged_files: list[tuple[str, Path]],
    lookup_entries: LookupEntries,
    recipe_registry: RecipeRegistry | None,
    parsed_lookup: dict[str, Any],
    parsed_lengths: dict[str, Any],
    probes: dict[str, AudioProbeInfo],
) -> list[ValidationIssue]:
    """Bind the adapter, module, coverage and exact staged bytes to the manifest."""
    from wow_voice_remaker.export import list_export_adapters

    issues: list[ValidationIssue] = []

    def mismatch(message: str, path: str = "generated/manifest.json") -> None:
        issues.append(ValidationIssue(
            code=VAL_MANIFEST_MISMATCH, severity="error", message=message, path=path
        ))

    spec = next(
        (s for s in list_export_adapters() if s.adapter_id == manifest.get("adapter_id")), None
    )
    try:
        part = manifest_part(manifest)
        if spec is not None and part is not None:
            spec = part_spec(spec, part.part, part.parts)
    except ValueError:
        spec = None
    if (
        spec is None
        or manifest.get("module_name") != spec.module_name
        or root.name != spec.module_name
        or manifest.get("game_flavor") != spec.game_flavor.value
        or manifest.get("interface_version") != spec.interface_version
        or manifest.get("target_clients") != list(spec.target_clients)
        or manifest.get("mastering_preset_id") != spec.required_preset_id
        or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or not isinstance(manifest.get("build_id"), str)
        or not manifest["build_id"].strip()
    ):
        mismatch("Manifest identity does not match the staged addon and adapter")
    else:
        issues.extend(validate_player_files(
            root, spec, manifest.get("locale"), parsed_lookup, parsed_lengths, probes,
        ))

    try:
        check_coverage(manifest, lookup_entries)
        registry = recipe_registry if recipe_registry is not None else RecipeRegistry.load_default()
        check_provenance(manifest, registry, lookup_entries)
    except (ValueError, RecipeValidationError, OSError) as exc:
        mismatch(str(exc))

    declared = manifest.get("files")
    if not isinstance(declared, Mapping):
        mismatch("Missing or invalid file inventory")
        return issues
    actual = {rel: path for rel, path in staged_files if rel != "generated/manifest.json"}
    for rel in sorted(set(actual) ^ set(declared)):
        mismatch("Staged file inventory differs from manifest", rel)
    for rel in sorted(set(actual) & set(declared)):
        meta = declared[rel]
        try:
            valid = (
                isinstance(meta, Mapping)
                and type(meta.get("byte_size")) is int
                and meta["byte_size"] == actual[rel].stat().st_size
                and meta.get("sha256") == sha256_file(actual[rel])
            )
        except OSError:
            valid = False
        if not valid:
            mismatch("File size or SHA-256 differs from manifest", rel)
    return issues


class StagingValidator:
    """Strict pre-packaging & pre-installation validator for staged VoiceOver addon builds."""

    def __init__(
        self,
        *,
        max_package_bytes: int | None = DEFAULT_MAX_PACKAGE_BYTES,
        min_duration_s: float = DEFAULT_MIN_DURATION_S,
        max_duration_s: float = DEFAULT_MAX_DURATION_S,
        recipe_registry: RecipeRegistry | None = None,
        tools: FFmpegTools | None = None,
    ) -> None:
        if max_package_bytes is not None and max_package_bytes < 0:
            raise ValueError(f"max_package_bytes must be >= 0, got {max_package_bytes}")
        self.max_package_bytes = (
            DEFAULT_MAX_PACKAGE_BYTES if max_package_bytes is None else max_package_bytes
        )
        self.min_duration_s = float(min_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.recipe_registry = recipe_registry
        self._tools = tools

    def _get_tools(self) -> FFmpegTools:
        if self._tools is None:
            self._tools = FFmpegTools.resolve()
        return self._tools

    def _validate_modules(
        self, root: Path, modules: tuple[Path, ...], max_package_bytes: int | None
    ) -> ValidationReport:
        reports = [self.validate(m, max_package_bytes=max_package_bytes) for m in modules]
        issues = [
            replace(issue, path=f"{module.name}/{issue.path}" if issue.path else module.name)
            for module, report in zip(modules, reports, strict=True) for issue in report.issues
        ]
        if all(report.passed for report in reports):
            issues += check_module_set(modules)
        return ValidationReport(
            staging_dir=str(root),
            passed=not any(issue.severity == "error" for issue in issues),
            issues=tuple(issues),
            checked_files=sum(report.checked_files for report in reports),
            checked_audio_files=sum(report.checked_audio_files for report in reports),
            total_bytes=sum(report.total_bytes for report in reports),
            validated_at=utc_now_iso(),
        )

    def validate(
        self,
        staging_dir: Path | str,
        *,
        max_package_bytes: int | None = None,
    ) -> ValidationReport:
        """Check one module, or every module of a divided build and how they fit together.

        The size limit applies to each module.
        """
        raw_root = Path(staging_dir)
        modules = module_dirs(raw_root)
        if modules != (raw_root,):
            return self._validate_modules(raw_root, modules, max_package_bytes)
        validated_at = utc_now_iso()
        issues: list[ValidationIssue] = []

        if not raw_root.is_dir():
            issues.append(
                ValidationIssue(
                    code=VAL_MISSING_REQUIRED_FILE,
                    severity="error",
                    message=f"Staging directory does not exist: {raw_root}",
                    path=str(raw_root),
                )
            )
            return ValidationReport(
                staging_dir=str(raw_root),
                passed=False,
                issues=tuple(issues),
                checked_files=0,
                checked_audio_files=0,
                total_bytes=0,
                validated_at=validated_at,
            )

        staging_root = raw_root.resolve()
        effective_max_bytes = (
            self.max_package_bytes if max_package_bytes is None else max_package_bytes
        )

        # ------------------------------------------------------------------
        # Check 6 & 7 & 8: Walk tree for symlinks/path escapes, case collisions, size
        # ------------------------------------------------------------------
        staged_files: list[tuple[str, Path]] = []
        seen_case_paths: dict[str, str] = {}
        total_bytes = 0

        for current_root, dirs, files in os.walk(staging_root, followlinks=False):
            root_path = Path(current_root)
            for name in sorted(dirs):
                entry = root_path / name
                rel = entry.relative_to(staging_root).as_posix()
                low = rel.lower()
                if low in seen_case_paths and seen_case_paths[low] != rel:
                    issues.append(
                        ValidationIssue(
                            code=VAL_CASE_PATH_COLLISION,
                            severity="error",
                            message=(
                                "Case-only directory path collision: "
                                f"{seen_case_paths[low]!r} vs {rel!r}"
                            ),
                            path=rel,
                            details={"existing": seen_case_paths[low], "colliding": rel},
                        )
                    )
                else:
                    seen_case_paths[low] = rel

                if entry.is_symlink():
                    try:
                        resolved_target = entry.resolve(strict=False)
                        escapes = not resolved_target.is_relative_to(staging_root)
                    except (OSError, RuntimeError):
                        escapes = True
                    issues.append(
                        ValidationIssue(
                            code=VAL_PATH_ESCAPE,
                            severity="error",
                            message=(
                                f"Symlink directory rejected in staging tree: {rel!r}"
                                + (" (escapes staging root)" if escapes else "")
                            ),
                            path=rel,
                            details={"escapes_root": escapes},
                        )
                    )

            for name in sorted(files):
                entry = root_path / name
                rel = entry.relative_to(staging_root).as_posix()
                low = rel.lower()
                if low in seen_case_paths and seen_case_paths[low] != rel:
                    issues.append(
                        ValidationIssue(
                            code=VAL_CASE_PATH_COLLISION,
                            severity="error",
                            message=(
                                "Case-only file path collision: "
                                f"{seen_case_paths[low]!r} vs {rel!r}"
                            ),
                            path=rel,
                            details={"existing": seen_case_paths[low], "colliding": rel},
                        )
                    )
                else:
                    seen_case_paths[low] = rel

                if entry.is_symlink():
                    try:
                        resolved_target = entry.resolve(strict=False)
                        escapes = not resolved_target.is_relative_to(staging_root)
                    except (OSError, RuntimeError):
                        escapes = True
                    issues.append(
                        ValidationIssue(
                            code=VAL_PATH_ESCAPE,
                            severity="error",
                            message=(
                                f"Symlink file rejected in staging tree: {rel!r}"
                                + (" (escapes staging root)" if escapes else "")
                            ),
                            path=rel,
                            details={"escapes_root": escapes},
                        )
                    )
                    continue

                if not entry.is_file():
                    issues.append(ValidationIssue(
                        code=VAL_PATH_ESCAPE, severity="error",
                        message="Staged entries must be regular files", path=rel,
                    ))
                    continue
                total_bytes += entry.stat().st_size
                staged_files.append((rel, entry))

        if effective_max_bytes is not None and total_bytes > effective_max_bytes:
            issues.append(
                ValidationIssue(
                    code=VAL_SIZE_LIMIT_EXCEEDED,
                    severity="error",
                    message=(
                        f"Total staged package size ({total_bytes} bytes) exceeds limit "
                        f"({effective_max_bytes} bytes)"
                    ),
                    path=str(staging_root),
                    details={"total_bytes": total_bytes, "max_package_bytes": effective_max_bytes},
                )
            )

        # ------------------------------------------------------------------
        # Do not follow rejected directory links or decode an oversized package.
        if any(issue.code in {VAL_PATH_ESCAPE, VAL_SIZE_LIMIT_EXCEEDED} for issue in issues):
            return ValidationReport(
                staging_dir=str(staging_root), passed=False, issues=tuple(issues),
                checked_files=len(staged_files), checked_audio_files=0, total_bytes=total_bytes,
                validated_at=validated_at,
            )

        # Check 1: Required files (.toc, lookup-data.lua, sound-length-data.lua, manifest.json)
        # ------------------------------------------------------------------
        expected_toc = staging_root / f"{staging_root.name}.toc"
        toc_path: Path | None = None
        if expected_toc.is_file() and not expected_toc.is_symlink():
            toc_path = expected_toc

        if toc_path is None:
            issues.append(
                ValidationIssue(
                    code=VAL_MISSING_REQUIRED_FILE,
                    severity="error",
                    message=f"Required addon .toc file missing (expected {expected_toc.name})",
                    path=expected_toc.name,
                )
            )
        else:
            # Verify every non-comment file listed in the .toc exists & doesn't escape
            try:
                toc_lines = toc_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError) as exc:
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_REQUIRED_FILE,
                        severity="error",
                        message=f"Unable to read TOC file {toc_path.name}: {exc}",
                        path=toc_path.name,
                    )
                )
                toc_lines = []
            listed_files: set[str] = set()
            for raw_line in toc_lines:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if _is_escaping_rel_path(line, staging_root):
                    issues.append(
                        ValidationIssue(
                            code=VAL_PATH_ESCAPE,
                            severity="error",
                            message=f"TOC entry escapes staging root: {line!r}",
                            path=toc_path.name,
                            details={"toc_entry": line},
                        )
                    )
                    continue
                norm = _normalize_rel_posix(line)
                listed_files.add(norm)
                target = staging_root / norm
                if not target.is_file() or target.is_symlink():
                    issues.append(
                        ValidationIssue(
                            code=VAL_MISSING_REQUIRED_FILE,
                            severity="error",
                            message=f"File referenced in {toc_path.name} is missing: {norm!r}",
                            path=norm,
                        )
                    )

            for required in (
                "generated/lookup-data.lua", "generated/sound-length-data.lua", MODULE_FILE,
            ):
                if required not in listed_files:
                    issues.append(ValidationIssue(
                        code=VAL_MISSING_REQUIRED_FILE, severity="error",
                        message=f"Missing TOC entry for {required}", path=toc_path.name,
                    ))

        lookup_rel = "generated/lookup-data.lua"
        lengths_rel = "generated/sound-length-data.lua"
        manifest_rel = "generated/manifest.json"

        lookup_path = staging_root / lookup_rel
        lengths_path = staging_root / lengths_rel
        manifest_path = staging_root / manifest_rel

        for req_rel, req_path in (
            (lookup_rel, lookup_path),
            (lengths_rel, lengths_path),
            (manifest_rel, manifest_path),
        ):
            if not req_path.is_file() or req_path.is_symlink():
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_REQUIRED_FILE,
                        severity="error",
                        message=f"Required file missing from staging tree: {req_rel}",
                        path=req_rel,
                    )
                )

        # ------------------------------------------------------------------
        # Check 2 & 3: Parse lookup-data.lua, duplicate keys, path escapes, missing audio
        # ------------------------------------------------------------------
        parsed_lookup: dict[str, Any] = {}
        parsed_lengths: dict[str, Any] = {}
        lookup_entries: list[tuple[str, str, dict[str, Any]]] = []
        referenced_audio_paths: dict[str, Path] = {}
        referenced_sound_ids: set[str] = set()

        if lookup_path.is_file() and not lookup_path.is_symlink():
            lookup_text = lookup_path.read_text(encoding="utf-8", errors="replace")
            syntax_ok, syntax_errors = check_lua_syntax_sanity(lookup_text)
            if not syntax_ok:
                for err in syntax_errors:
                    issues.append(
                        ValidationIssue(
                            code=VAL_LUA_SYNTAX_ERROR,
                            severity="error",
                            message=f"Syntax check failed for {lookup_rel}: {err}",
                            path=lookup_rel,
                        )
                    )
            else:
                # Duplicate table key detection (catches raw Lua duplicate keys!)
                dup_keys = find_duplicate_lua_table_keys(lookup_text)
                for table_path, dup_key in dup_keys:
                    issues.append(
                        ValidationIssue(
                            code=VAL_DUPLICATE_LOOKUP_KEY,
                            severity="error",
                            message=(
                                f"Duplicate lookup key {dup_key!r} inside Lua table {table_path!r}"
                            ),
                            path=lookup_rel,
                            details={"table_path": table_path, "duplicate_key": dup_key},
                        )
                    )

                try:
                    parsed_lookup = parse_lua_assignments(lookup_text)
                    lookup_entries = _extract_lookup_entries(parsed_lookup)
                except LuaParseError as exc:
                    issues.append(
                        ValidationIssue(
                            code=VAL_LUA_SYNTAX_ERROR,
                            severity="error",
                            message=f"Failed parsing {lookup_rel}: {exc}",
                            path=lookup_rel,
                        )
                    )

        seen_lookup_case_paths: dict[str, str] = {}
        for category, key, entry in lookup_entries:
            sound_id = str(entry.get("sound_id", "")).strip()
            raw_audio_rel = str(entry.get("path", "")).strip()
            if sound_id:
                referenced_sound_ids.add(sound_id)

            if not raw_audio_rel:
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_AUDIO_FILE,
                        severity="error",
                        message=f"Lookup entry {category}[{key!r}] is missing an audio 'path'",
                        path=lookup_rel,
                        details={"category": category, "lookup_key": key},
                    )
                )
                continue

            if _is_escaping_rel_path(raw_audio_rel, staging_root):
                issues.append(
                    ValidationIssue(
                        code=VAL_PATH_ESCAPE,
                        severity="error",
                        message=(
                            f"Audio path in lookup entry {category}[{key!r}] escapes staging "
                            f"root: {raw_audio_rel!r}"
                        ),
                        path=raw_audio_rel,
                        details={"category": category, "lookup_key": key},
                    )
                )
                continue

            norm_rel = _normalize_rel_posix(raw_audio_rel)
            low_rel = norm_rel.lower()
            if low_rel in seen_lookup_case_paths and seen_lookup_case_paths[low_rel] != norm_rel:
                issues.append(
                    ValidationIssue(
                        code=VAL_CASE_PATH_COLLISION,
                        severity="error",
                        message=(
                            "Case-only collision in lookup audio paths: "
                            f"{seen_lookup_case_paths[low_rel]!r} vs {norm_rel!r}"
                        ),
                        path=norm_rel,
                    )
                )
            else:
                seen_lookup_case_paths[low_rel] = norm_rel

            audio_target = staging_root / norm_rel
            if audio_target.is_symlink():
                issues.append(
                    ValidationIssue(
                        code=VAL_PATH_ESCAPE,
                        severity="error",
                        message=f"Referenced audio path is a symlink: {norm_rel!r}",
                        path=norm_rel,
                    )
                )
            elif not audio_target.is_file():
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_AUDIO_FILE,
                        severity="error",
                        message=(
                            f"Audio file referenced by {category}[{key!r}] is missing from "
                            f"staging: {norm_rel!r}"
                        ),
                        path=norm_rel,
                        details={"category": category, "lookup_key": key, "sound_id": sound_id},
                    )
                )
            else:
                referenced_audio_paths[norm_rel] = audio_target

        # ------------------------------------------------------------------
        # Check 5: Parse sound-length-data.lua & verify duration presence/plausibility
        # ------------------------------------------------------------------
        sound_lengths: dict[str, Any] = {}
        if lengths_path.is_file() and not lengths_path.is_symlink():
            lengths_text = lengths_path.read_text(encoding="utf-8", errors="replace")
            syntax_ok, syntax_errors = check_lua_syntax_sanity(lengths_text)
            if not syntax_ok:
                for err in syntax_errors:
                    issues.append(
                        ValidationIssue(
                            code=VAL_LUA_SYNTAX_ERROR,
                            severity="error",
                            message=f"Syntax check failed for {lengths_rel}: {err}",
                            path=lengths_rel,
                        )
                    )
            else:
                for table_path, dup_key in find_duplicate_lua_table_keys(lengths_text):
                    issues.append(
                        ValidationIssue(
                            code=VAL_DUPLICATE_LOOKUP_KEY,
                            severity="error",
                            message=(
                                f"Duplicate sound length key {dup_key!r} inside {table_path!r}"
                            ),
                            path=lengths_rel,
                            details={"table_path": table_path, "duplicate_key": dup_key},
                        )
                    )
                try:
                    parsed_lengths = parse_lua_assignments(lengths_text)
                    sound_lengths = _extract_sound_lengths(parsed_lengths)
                except LuaParseError as exc:
                    issues.append(
                        ValidationIssue(
                            code=VAL_LUA_SYNTAX_ERROR,
                            severity="error",
                            message=f"Failed parsing {lengths_rel}: {exc}",
                            path=lengths_rel,
                        )
                    )

        # Verify every sound_id in lookup has a plausible duration
        for sid in sorted(referenced_sound_ids):
            if sid not in sound_lengths:
                issues.append(
                    ValidationIssue(
                        code=VAL_IMPLAUSIBLE_DURATION,
                        severity="error",
                        message=f"Sound ID {sid!r} is missing from {lengths_rel}",
                        path=lengths_rel,
                        details={"sound_id": sid},
                    )
                )

        # Verify durations in sound-length-data.lua are in (min_duration_s, max_duration_s]
        for sid, raw_val in sorted(sound_lengths.items()):
            if isinstance(raw_val, bool) or not isinstance(raw_val, int | float):
                issues.append(
                    ValidationIssue(
                        code=VAL_IMPLAUSIBLE_DURATION,
                        severity="error",
                        message=(
                            f"Non-numeric duration for sound ID {sid!r} "
                            f"in {lengths_rel}: {raw_val!r}"
                        ),
                        path=lengths_rel,
                        details={"sound_id": sid, "value": raw_val},
                    )
                )
                continue
            dur = float(raw_val)
            if not math.isfinite(dur) or dur <= self.min_duration_s or dur > self.max_duration_s:
                issues.append(
                    ValidationIssue(
                        code=VAL_IMPLAUSIBLE_DURATION,
                        severity="error",
                        message=(
                            f"Implausible duration {dur}s for sound ID {sid!r} "
                            f"(must be > {self.min_duration_s}s and <= {self.max_duration_s}s)"
                        ),
                        path=lengths_rel,
                        details={
                            "sound_id": sid,
                            "duration_s": dur,
                            "min_duration_s": self.min_duration_s,
                            "max_duration_s": self.max_duration_s,
                        },
                    )
                )

        # ------------------------------------------------------------------
        # Check 4: Real FFmpeg decode-back on every staged & referenced audio file
        # ------------------------------------------------------------------
        audio_to_verify: dict[str, Path] = dict(referenced_audio_paths)
        for rel, file_path in staged_files:
            if file_path.suffix.lower() in _AUDIO_EXTENSIONS:
                audio_to_verify.setdefault(rel, file_path)

        probes: dict[str, AudioProbeInfo] = {}
        checked_audio = 0
        if audio_to_verify:
            tools = self._get_tools()
            items = sorted(audio_to_verify.items())
            checked_audio = len(items)

            def _check_audio(
                pair: tuple[str, Path],
            ) -> tuple[str, bool, AudioProbeInfo | None, str | None]:
                rel_p, a_path = pair
                dec_ok = verify_decode_back(a_path, tools=tools)
                try:
                    return rel_p, dec_ok, probe_audio(a_path, tools=tools), None
                except AudioMasteringError as exc:
                    return rel_p, dec_ok, None, str(exc)

            workers = min(cpu_worker_count(), len(items))
            if workers == 1:
                results = [_check_audio(pair) for pair in items]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_check_audio, items))

            for rel, decode_ok, info, probe_err in results:
                if info:
                    probes[rel] = info
                if not decode_ok or not info or info.duration_ms <= 0:
                    issues.append(
                        ValidationIssue(
                            code=VAL_AUDIO_DECODE_FAILED,
                            severity="error",
                            message=f"FFmpeg decode-back verification failed for {rel!r}",
                            path=rel,
                            details={"decode_ok": decode_ok, "probe_error": probe_err},
                        )
                    )

        # ------------------------------------------------------------------
        # Check 9: Manifest parsing, path escapes in manifest, and disclosures
        # ------------------------------------------------------------------
        if manifest_path.is_file() and not manifest_path.is_symlink():
            try:
                manifest_data = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError) as exc:
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_DISCLOSURE,
                        severity="error",
                        message=f"Failed to parse {manifest_rel}: {exc}",
                        path=manifest_rel,
                    )
                )
                manifest_data = None

            if isinstance(manifest_data, Mapping):
                issues.extend(
                    validate_manifest_disclosures(
                        manifest_data,
                        recipe_registry=self.recipe_registry,
                    )
                )
                issues.extend(_validate_inventory(
                    manifest_data, staging_root, staged_files, lookup_entries, self.recipe_registry,
                    parsed_lookup, parsed_lengths, probes,
                ))
                manifest_files = manifest_data.get("files")
                if isinstance(manifest_files, Mapping):
                    for m_rel in manifest_files:
                        if _is_escaping_rel_path(str(m_rel), staging_root):
                            issues.append(
                                ValidationIssue(
                                    code=VAL_PATH_ESCAPE,
                                    severity="error",
                                    message=f"Manifest file entry escapes staging root: {m_rel!r}",
                                    path=str(m_rel),
                                )
                            )
            else:
                issues.append(
                    ValidationIssue(
                        code=VAL_MISSING_DISCLOSURE,
                        severity="error",
                        message=f"{manifest_rel} root must be a JSON object",
                        path=manifest_rel,
                    )
                )

        passed = not any(issue.severity == "error" for issue in issues)
        return ValidationReport(
            staging_dir=str(staging_root),
            passed=passed,
            issues=tuple(issues),
            checked_files=len(staged_files),
            checked_audio_files=checked_audio,
            total_bytes=total_bytes,
            validated_at=validated_at,
        )


__all__ = [
    "DEFAULT_MAX_DURATION_S",
    "DEFAULT_MAX_PACKAGE_BYTES",
    "DEFAULT_MIN_DURATION_S",
    "StagingValidator",
    "VAL_AUDIO_DECODE_FAILED",
    "VAL_AUDIO_FORMAT_MISMATCH",
    "VAL_CASE_PATH_COLLISION",
    "VAL_DUPLICATE_LOOKUP_KEY",
    "VAL_IMPLAUSIBLE_DURATION",
    "VAL_LUA_SYNTAX_ERROR",
    "VAL_MANIFEST_MISMATCH",
    "VAL_MISSING_AUDIO_FILE",
    "VAL_MISSING_DISCLOSURE",
    "VAL_MISSING_REQUIRED_FILE",
    "VAL_PATH_ESCAPE",
    "VAL_PLAYER_CONTRACT",
    "VAL_SIZE_LIMIT_EXCEEDED",
]
