"""Project workspace paths, configuration persistence, WoW discovery, and system doctor."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from wow_voice_remaker.domain import (
    ConfigError,
    DoctorReport,
    DynamicVarPolicy,
    GameFlavor,
    ProjectConfig,
)

REQUIRED_FFMPEG_ENCODERS: tuple[str, ...] = (
    "pcm_s16le",
    "flac",
    "libmp3lame",
    "libvorbis",
)
NO_GPU_STATUS = "no_gpu_detected (CPU/mock mode ready)"

_ENCODER_LINE_RE = re.compile(r"^\s*[A-Z.]{6}\s+(\S+)\s")
_WOW_FLAVOR_DIRS = frozenset(
    {
        "_classic_era_",
        "_classic_",
        "_anniversary_",
        "_classic_beta_",
        "_retail_",
    }
)
_WOW_EXECUTABLES = frozenset(
    {
        "Wow.exe",
        "WowClassic.exe",
        "World of Warcraft Launcher.exe",
    }
)
_FLAVOR_DEFAULTS: dict[GameFlavor, tuple[str, str]] = {
    GameFlavor.CLASSIC_ERA: ("classic", "vanilla"),
    GameFlavor.TBC_ANNIVERSARY: ("classic", "tbc"),
    GameFlavor.LEGACY_1_12_1: ("legacy", "vanilla"),
    GameFlavor.LEGACY_2_4_3: ("legacy", "tbc"),
}


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Canonical filesystem layout for a user-selected production workspace."""

    root: Path
    db_path: Path
    logs_dir: Path
    data_dir: Path
    raw_dir: Path
    references_dir: Path
    cache_dir: Path
    masters_dir: Path
    delivery_dir: Path
    staging_dir: Path
    exports_dir: Path

    @classmethod
    def from_root(cls, path: Path | str) -> ProjectPaths:
        root = Path(path).expanduser().resolve()
        data_dir = root / "data"
        return cls(
            root=root,
            db_path=root / "project.sqlite3",
            logs_dir=root / "logs",
            data_dir=data_dir,
            raw_dir=data_dir / "raw",
            references_dir=data_dir / "references",
            cache_dir=data_dir / "cache",
            masters_dir=data_dir / "masters",
            delivery_dir=data_dir / "delivery",
            staging_dir=data_dir / "staging",
            exports_dir=data_dir / "exports",
        )

    @property
    def config_path(self) -> Path:
        return self.root / "project.json"

    def ensure_directories(self) -> None:
        """Create all workspace directories idempotently."""
        for directory in (
            self.root,
            self.logs_dir,
            self.data_dir,
            self.raw_dir,
            self.references_dir,
            self.cache_dir,
            self.masters_dir,
            self.delivery_dir,
            self.staging_dir,
            self.exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "db_path": str(self.db_path),
            "config_path": str(self.config_path),
            "logs_dir": str(self.logs_dir),
            "data_dir": str(self.data_dir),
            "raw_dir": str(self.raw_dir),
            "references_dir": str(self.references_dir),
            "cache_dir": str(self.cache_dir),
            "masters_dir": str(self.masters_dir),
            "delivery_dir": str(self.delivery_dir),
            "staging_dir": str(self.staging_dir),
            "exports_dir": str(self.exports_dir),
        }


def flavor_defaults(game_flavor: GameFlavor | str) -> tuple[str, str]:
    """Return canonical (build_family, expansion) defaults for a GameFlavor."""
    flavor = game_flavor if isinstance(game_flavor, GameFlavor) else GameFlavor(game_flavor)
    return _FLAVOR_DEFAULTS[flavor]


def cpu_worker_count(max_workers: int | None = None) -> int:
    """Budget CPU workers within process affinity and leave headroom in automatic mode."""
    if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
        raise ValueError("max_workers must be a positive integer")
    if hasattr(os, "process_cpu_count"):
        available = os.process_cpu_count() or 1
    elif hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0)) or 1
    else:
        available = os.cpu_count() or 1
    if max_workers is None:
        return min(8, max(1, available - 1))
    return min(max_workers, available)


def build_project_config(
    *,
    name: str,
    game_flavor: GameFlavor | str = GameFlavor.CLASSIC_ERA,
    locale: str = "enUS",
    project_id: str | None = None,
    dynamic_var_policy: DynamicVarPolicy | str = DynamicVarPolicy.STRICT_NEUTRAL,
    default_tts_provider: str = "synthetic-tts-local",
    default_mastering_preset: str | None = None,
) -> ProjectConfig:
    """Create a validated ProjectConfig with flavor-appropriate defaults."""
    clean_name = name.strip()
    if not clean_name:
        raise ConfigError("Project name must be non-empty")
    clean_locale = locale.strip()
    if not clean_locale:
        raise ConfigError("Project locale must be non-empty")

    try:
        flavor = game_flavor if isinstance(game_flavor, GameFlavor) else GameFlavor(game_flavor)
    except ValueError as exc:
        raise ConfigError(f"Unsupported game_flavor: {game_flavor!r}") from exc

    try:
        policy = (
            dynamic_var_policy
            if isinstance(dynamic_var_policy, DynamicVarPolicy)
            else DynamicVarPolicy(dynamic_var_policy)
        )
    except ValueError as exc:
        raise ConfigError(f"Unsupported dynamic_var_policy: {dynamic_var_policy!r}") from exc

    build_family, expansion = flavor_defaults(flavor)
    preset = default_mastering_preset
    if preset is None:
        preset = {
            GameFlavor.CLASSIC_ERA: "classic_voiceover_mp3_64k",
            GameFlavor.TBC_ANNIVERSARY: "tbc_voiceover_mp3_64k",
            GameFlavor.LEGACY_1_12_1: "legacy_112_mp3_cbr",
            GameFlavor.LEGACY_2_4_3: "legacy_243_mp3_cbr",
        }[flavor]

    pid = project_id.strip() if project_id else f"proj-{uuid.uuid4().hex[:12]}"
    return ProjectConfig(
        project_id=pid,
        name=clean_name,
        game_flavor=flavor,
        build_family=build_family,
        expansion=expansion,
        locale=clean_locale,
        dynamic_var_policy=policy,
        default_tts_provider=default_tts_provider,
        default_mastering_preset=preset,
    )


def save_project_config(paths: ProjectPaths, config: ProjectConfig) -> Path:
    """Atomically write `project.json` inside the project root."""
    paths.ensure_directories()
    target = paths.config_path
    tmp_path = target.with_name(f".project.{uuid.uuid4().hex}.tmp")
    content = json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ConfigError(f"Failed to write project config at {target}: {exc}") from exc
    return target


def load_project_config(paths: ProjectPaths) -> ProjectConfig:
    """Load and validate `project.json` from a project workspace."""
    target = paths.config_path
    if not target.is_file():
        raise ConfigError(f"Project configuration file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Failed to read project config at {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Project config at {target} must be a JSON object")

    try:
        return ProjectConfig(
            project_id=str(raw["project_id"]).strip(),
            name=str(raw["name"]).strip(),
            game_flavor=GameFlavor(raw.get("game_flavor", GameFlavor.CLASSIC_ERA.value)),
            build_family=str(raw.get("build_family", "classic")).strip(),
            expansion=str(raw.get("expansion", "vanilla")).strip(),
            locale=str(raw.get("locale", "enUS")).strip(),
            dynamic_var_policy=DynamicVarPolicy(
                raw.get("dynamic_var_policy", DynamicVarPolicy.STRICT_NEUTRAL.value)
            ),
            default_tts_provider=str(raw.get("default_tts_provider", "synthetic-tts-local")),
            default_mastering_preset=str(
                raw.get("default_mastering_preset", "classic_voiceover_mp3_64k")
            ),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid project config at {target}: {exc}") from exc


def find_repo_root(start: Path | str | None = None) -> Path:
    """Find the installed catalogs, or the source root in editable and Electron builds."""
    package = Path(__file__).resolve().parent
    if start is not None:
        origin = Path(start).expanduser().resolve()
        for directory in (origin, *origin.parents):
            if (directory / "recipes" / "models.json").is_file():
                return directory
    for directory in (package / "_data", package.parent.parent):
        if (directory / "recipes" / "models.json").is_file():
            return directory
    raise ConfigError("Missing studio assets. Reinstall the package or restore the recipes.")


def default_recipes_dir() -> Path:
    """Return the active directory containing reviewed model/archetype recipes."""
    override = os.environ.get("WOW_VR_RECIPES_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return find_repo_root() / "recipes"


def _looks_like_wow_install(directory: Path) -> bool:
    try:
        if not directory.is_dir():
            return False
        entries = {entry.name for entry in directory.iterdir()}
    except OSError:
        return False

    if entries & _WOW_FLAVOR_DIRS:
        return True
    if (directory / "Interface" / "AddOns").is_dir():
        return True
    if (entries & _WOW_EXECUTABLES) and ("Data" in entries or "Interface" in entries):
        return True
    return False


def _safe_glob(base: Path, pattern: str) -> list[Path]:
    try:
        if not base.is_dir():
            return []
        return sorted(base.glob(pattern))
    except OSError:
        return []


def discover_wow_installations(extra_roots: Iterable[Path | str] = ()) -> tuple[str, ...]:
    """Safely probe common Linux (Wine/Lutris/Steam/Bottles) and Windows WoW install paths."""
    candidates: list[Path] = []

    for raw_root in extra_roots:
        if not raw_root:
            continue
        root_path = Path(raw_root).expanduser()
        candidates.append(root_path)
        candidates.append(root_path / "World of Warcraft")

    env_dir = os.environ.get("WOW_INSTALL_DIR", "").strip()
    if env_dir:
        env_path = Path(env_dir).expanduser()
        candidates.append(env_path)
        candidates.append(env_path / "World of Warcraft")

    home = Path.home()
    system_name = platform.system()

    if system_name == "Windows":
        candidates.extend(
            [
                Path(r"C:\Program Files (x86)\World of Warcraft"),
                Path(r"C:\Program Files\World of Warcraft"),
                Path(r"D:\Games\World of Warcraft"),
                Path(r"D:\World of Warcraft"),
            ]
        )
    else:
        wow_rel = Path("drive_c") / "Program Files (x86)" / "World of Warcraft"
        candidates.extend(
            [
                home / "Games" / "battlenet" / wow_rel,
                home / "Games" / "battle-net" / wow_rel,
                home / "Games" / "world-of-warcraft" / wow_rel,
                home / ".wine" / wow_rel,
            ]
        )
        steam_bases = (
            home / ".local" / "share" / "Steam" / "steamapps" / "compatdata",
            home / ".steam" / "steam" / "steamapps" / "compatdata",
            home
            / ".var"
            / "app"
            / "com.valvesoftware.Steam"
            / ".local"
            / "share"
            / "Steam"
            / "steamapps"
            / "compatdata",
        )
        for steam_base in steam_bases:
            candidates.extend(_safe_glob(steam_base, f"*/pfx/{wow_rel.as_posix()}"))

        bottles_base = (
            home / ".var" / "app" / "com.usebottles.bottles" / "data" / "bottles" / "bottles"
        )
        candidates.extend(_safe_glob(bottles_base, f"*/{wow_rel.as_posix()}"))

    discovered: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if _looks_like_wow_install(candidate):
            try:
                resolved = str(candidate.resolve())
            except OSError:
                resolved = str(candidate)
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(resolved)

    return tuple(discovered)


def _probe_ffmpeg_encoders(ffmpeg_path: str | None) -> tuple[str, ...]:
    if not ffmpeg_path:
        return ()
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ()

    if proc.returncode != 0:
        return ()

    available: set[str] = set()
    for line in proc.stdout.splitlines():
        match = _ENCODER_LINE_RE.match(line)
        if match:
            available.add(match.group(1))

    return tuple(enc for enc in REQUIRED_FFMPEG_ENCODERS if enc in available)


def _probe_nvidia_gpu() -> tuple[str, str | None, int | None, int | None]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return (NO_GPU_STATUS, None, None, None)

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (NO_GPU_STATUS, None, None, None)

    if proc.returncode != 0:
        return (NO_GPU_STATUS, None, None, None)

    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) >= 3:
            try:
                total_mb = int(float(parts[1]))
                free_mb = int(float(parts[2]))
            except ValueError:
                continue
            return ("gpu_detected", parts[0], total_mb, free_mb)

    return (NO_GPU_STATUS, None, None, None)


def _disk_free_gb_for_path(target: Path | str | None) -> float:
    probe = Path(target).expanduser().resolve() if target is not None else Path.cwd().resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return round(usage.free / (1024**3), 2)


def run_doctor(
    project_root: Path | str | None = None,
    *,
    extra_wow_roots: Iterable[Path | str] = (),
) -> DoctorReport:
    """Inspect local Python, SQLite, FFmpeg, GPU, disk, optional extras, and WoW installs."""
    warnings: list[str] = []

    python_supported = sys.version_info >= (3, 11)
    if not python_supported:
        warnings.append(
            f"Python >= 3.11 is required; detected {platform.python_version()}."
        )

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path is None:
        warnings.append("ffmpeg binary not found in PATH; audio mastering will be unavailable.")
    if ffprobe_path is None:
        warnings.append("ffprobe binary not found in PATH; audio inspection will be unavailable.")

    verified_encoders = _probe_ffmpeg_encoders(ffmpeg_path)
    if ffmpeg_path is not None:
        missing_encoders = [
            enc for enc in REQUIRED_FFMPEG_ENCODERS if enc not in verified_encoders
        ]
        if missing_encoders:
            warnings.append(
                "ffmpeg is missing required encoders: " + ", ".join(missing_encoders)
            )

    gpu_status, gpu_name, vram_total_mb, vram_free_mb = _probe_nvidia_gpu()
    if gpu_status == NO_GPU_STATUS:
        warnings.append(
            "No NVIDIA GPU detected; CPU/mock mode is ready for tests, corpus prep, mastering, "
            "and export."
        )
    elif vram_total_mb is not None and vram_total_mb < 20000:
        warnings.append(
            f"Detected GPU VRAM ({vram_total_mb} MiB) is below the 24 GB RTX 4090 target; "
            "select compact local models."
        )

    disk_free_gb = _disk_free_gb_for_path(project_root)
    if disk_free_gb < 10.0:
        warnings.append(
            f"Low free disk space ({disk_free_gb:.2f} GB); >= 10 GB is recommended for workspaces."
        )

    pyside6_available = importlib.util.find_spec("PySide6") is not None
    keyring_available = importlib.util.find_spec("keyring") is not None
    wow_candidates = discover_wow_installations(extra_roots=extra_wow_roots)

    return DoctorReport(
        platform_name=platform.platform(),
        python_version=platform.python_version(),
        python_supported=python_supported,
        sqlite_version=sqlite3.sqlite_version,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        ffmpeg_encoders=verified_encoders,
        gpu_status=gpu_status,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        disk_free_gb=disk_free_gb,
        pyside6_available=pyside6_available,
        keyring_available=keyring_available,
        wow_install_candidates=wow_candidates,
        warnings=tuple(warnings),
    )
