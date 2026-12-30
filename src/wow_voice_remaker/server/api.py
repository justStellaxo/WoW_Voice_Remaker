"""Pure-Python stdlib loopback JSON HTTP API server wrapping `StudioService` & `cookbook`.

Binds strictly to `127.0.0.1` and enforces a per-session random Bearer token on
every non-health endpoint. Designed to be spawned by the Electron main process
(or tested directly on an ephemeral loopback port `127.0.0.1:0`).
"""

from __future__ import annotations

import argparse
import hmac
import http.server
import json
import logging
import math
import secrets
import signal
import sys
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.presets import get_preset
from wow_voice_remaker.config import (
    default_recipes_dir,
    run_doctor,
    save_project_config,
)
from wow_voice_remaker.cookbook.downloader import (
    DEFAULT_HF_HUB_BASE_URL,
    HF_TOKEN_SECRET_KEY,
    DownloadCancelledError,
    DownloadProgress,
    HuggingFaceProvisioner,
    ProvisionResult,
    default_models_root,
    load_cookbook_state,
    save_cookbook_state,
)
from wow_voice_remaker.cookbook.matcher import (
    HardwareProfile,
    evaluate_models_fit,
    evaluate_presets_fit,
    load_cookbook_presets,
)
from wow_voice_remaker.domain import (
    ConfigError,
    DoctorReport,
    ExportValidationError,
    ModelTask,
    ProvenanceError,
    RecipeValidationError,
    RemakerError,
    SecurityError,
    strict_json_loads,
    utc_now_iso,
)
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.security.secrets import (
    KeyringSecretStore,
    LogRedactor,
    SecretStore,
    get_default_secret_store,
)
from wow_voice_remaker.services.studio_service import StudioService

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
_MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB


def _boolean(body: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = body.get(key, default)
    if type(value) is not bool:
        raise ConfigError(f"Field {key!r} must be a JSON boolean")
    return value


def _text(body: Mapping[str, Any], key: str, default: str | None = None) -> str:
    value = body.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Field {key!r} must be a non-empty string")
    return value.strip()


def _integer(body: Mapping[str, Any], key: str, default: int, minimum: int = 1) -> int:
    value = body.get(key, default)
    if type(value) is not int or value < minimum or value > 2**63 - 1:
        raise ConfigError(f"Field {key!r} must be an integer of at least {minimum}")
    return value


def _optional_limit(body: Mapping[str, Any], key: str) -> int | None:
    return _integer(body, key, 0, minimum=0) if key in body else None


def _strings(body: Mapping[str, Any], key: str) -> list[str] | None:
    if key not in body:
        return None
    ids = body[key]
    if not isinstance(ids, list) or not all(isinstance(i, str) and i.strip() for i in ids):
        raise ConfigError(f"Field {key!r} must be an array of non-empty strings")
    return ids


def _is_allowed_origin(origin: str | None) -> bool:
    """Allow Electron (`null`, `file://`) and loopback HTTP origins only."""
    if not origin:
        return True
    cleaned = origin.strip()
    if cleaned == "null" or cleaned.startswith("file://"):
        return True
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost"):
        return True
    return False


@dataclass
class _ProvisionJobRecord:
    job_id: str
    preset_id: str | None
    recipe_ids: tuple[str, ...]
    status: str = "queued"
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "preset_id": self.preset_id,
            "recipe_ids": list(self.recipe_ids),
            "status": self.status,
            "progress": dict(self.progress),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "cancel_requested": self.cancel_event.is_set(),
        }


class StudioAPIServer:
    """Thread-safe local-only JSON HTTP API server backed by `StudioService`."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        project_root: Path | str | None = None,
        recipes_dir: Path | str | None = None,
        models_root: Path | str | None = None,
        hf_hub_base_url: str = DEFAULT_HF_HUB_BASE_URL,
        secret_store: SecretStore | None = None,
        doctor_fn: Callable[[Path | None], DoctorReport] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        clean_host = host.strip()
        if clean_host not in _ALLOWED_LOOPBACK_HOSTS:
            raise SecurityError(
                f"StudioAPIServer must bind strictly to loopback (127.0.0.1/localhost), "
                f"refusing host {host!r}"
            )

        self._host = "127.0.0.1"
        self._requested_port = int(port)
        self._token = token.strip() if token else secrets.token_urlsafe(32)
        if not self._token:
            raise SecurityError("Session bearer token must be non-empty")

        self._recipes_dir = (
            Path(recipes_dir).expanduser().resolve() if recipes_dir is not None else None
        )
        self._models_root = (
            Path(models_root).expanduser().resolve()
            if models_root is not None
            else default_models_root()
        )
        self._hf_hub_base_url = hf_hub_base_url.rstrip("/")
        self._secret_store = secret_store or get_default_secret_store()
        self._doctor_fn = doctor_fn
        self._project_lock = threading.RLock()
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, _ProvisionJobRecord] = {}
        self._active_cookbook_state: dict[str, Any] | None = None
        self._activation_epoch = 0
        self._project_root: Path | None = None

        self._redactor = LogRedactor(secrets=(self._token,))
        existing_hf = self._secret_store.get_secret(HF_TOKEN_SECRET_KEY)
        if existing_hf:
            self._redactor.register_secret(existing_hf)

        self._logger = logger or logging.getLogger("wow_voice_remaker.server.api")
        if self._redactor not in self._logger.filters:
            self._logger.addFilter(self._redactor)

        if project_root is not None:
            self._open_project_locked(Path(project_root))

        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._serving_foreground = False

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self._requested_port
        return int(self._httpd.server_address[1])

    @property
    def token(self) -> str:
        return self._token

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def project_root(self) -> Path | None:
        with self._project_lock:
            return self._project_root

    def _effective_recipes_dir(self) -> Path:
        return self._recipes_dir if self._recipes_dir is not None else default_recipes_dir()

    def _load_registry(self) -> RecipeRegistry:
        return RecipeRegistry.load_from_file(self._effective_recipes_dir() / "models.json")

    def _load_presets(self, registry: RecipeRegistry) -> tuple[Any, ...]:
        return load_cookbook_presets(
            self._effective_recipes_dir() / "cookbook_presets.json",
            registry=registry,
        )

    def _build_provisioner(self, registry: RecipeRegistry) -> HuggingFaceProvisioner:
        return HuggingFaceProvisioner(
            models_root=self._models_root,
            hf_hub_base_url=self._hf_hub_base_url,
            secret_store=self._secret_store,
            registry=registry,
            logger=self._logger,
            redactor=self._redactor,
        )

    def _open_project_locked(self, project_root: Path | str) -> dict[str, Any]:
        with self._project_lock:
            with StudioService.open(project_root, recipes_dir=self._recipes_dir) as svc:
                cfg = svc.config
                paths = svc.paths
                self._active_cookbook_state = load_cookbook_state(paths.root)
                self._project_root = paths.root
                self._activation_epoch += 1
                return {
                    "ok": True,
                    "project": cfg.to_dict(),
                    "paths": paths.to_dict(),
                    "cookbook_state": self._active_cookbook_state,
                }

    def _init_project_locked(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        raw_root = payload.get("project_root")
        if not isinstance(raw_root, str) or not raw_root.strip():
            raise ConfigError("Field 'project_root' is required")
        with self._project_lock:
            with StudioService.init_project(
                raw_root.strip(),
                name=payload.get("name"),
                game_flavor=payload.get("game_flavor", "classic_era"),
                locale=payload.get("locale", "enUS"),
                dynamic_var_policy=payload.get("dynamic_var_policy", "strict_neutral"),
                default_tts_provider=payload.get(
                    "default_tts_provider", "synthetic-tts-local"
                ),
                default_mastering_preset=payload.get("default_mastering_preset"),
                recipes_dir=self._recipes_dir,
            ) as svc:
                cfg = svc.config
                paths = svc.paths
                self._project_root = paths.root
                self._activation_epoch += 1
                self._active_cookbook_state = None
                return {
                    "ok": True,
                    "project": cfg.to_dict(),
                    "paths": paths.to_dict(),
                }

    def _with_service(self, fn: Callable[[StudioService], Any]) -> Any:
        with self._project_lock:
            if self._project_root is None:
                raise ConfigError(
                    "No active project workspace. Call POST /api/project/init or "
                    "POST /api/project/open first."
                )
            with StudioService.open(self._project_root, recipes_dir=self._recipes_dir) as svc:
                return fn(svc)

    def _run_doctor(self) -> DoctorReport:
        with self._project_lock:
            root = self._project_root
        if self._doctor_fn is not None:
            return self._doctor_fn(root)
        return run_doctor(project_root=root)

    def _is_hf_token_configured(self) -> bool:
        val = self._secret_store.get_secret(HF_TOKEN_SECRET_KEY)
        return bool(val and val.strip())

    def _activate_preset_or_provider(
        self,
        *,
        preset_id: str | None = None,
        provider_id: str | None = None,
        mastering_preset_id: str | None = None,
        provisioned: Sequence[ProvisionResult] = (),
    ) -> dict[str, Any]:
        registry = self._load_registry()
        presets = self._load_presets(registry)
        by_id = {p.id: p for p in presets}

        chosen_preset = None
        if preset_id:
            if preset_id not in by_id:
                raise KeyError(f"Unknown cookbook preset id: {preset_id!r}")
            chosen_preset = by_id[preset_id]

        resolved_provider = provider_id or (
            chosen_preset.tts_recipe_id if chosen_preset is not None else None
        )
        if resolved_provider is None:
            raise ConfigError("Either 'preset_id' or 'provider_id' must be provided")
        if resolved_provider not in registry:
            raise KeyError(f"Unknown model recipe id: {resolved_provider!r}")
        if registry.get(resolved_provider).task != ModelTask.TTS:
            raise ConfigError("The voice provider must be a TTS recipe")
        if chosen_preset is not None and resolved_provider != chosen_preset.tts_recipe_id:
            raise ConfigError("Provider conflicts with the selected preset")

        resolved_mastering = mastering_preset_id or (
            chosen_preset.mastering_preset_id if chosen_preset is not None else None
        )
        if resolved_mastering is not None:
            get_preset(resolved_mastering)

        state: dict[str, Any] = {
            "schema_version": "1.0",
            "active_preset_id": chosen_preset.id if chosen_preset is not None else None,
            "active_preset_title": chosen_preset.title if chosen_preset is not None else None,
            "tts_recipe_id": resolved_provider,
            "voice_design_recipe_id": (
                chosen_preset.voice_design_recipe_id if chosen_preset is not None else None
            ),
            "text_recipe_id": (
                chosen_preset.text_recipe_id if chosen_preset is not None else None
            ),
            "asr_recipe_id": (
                chosen_preset.asr_recipe_id if chosen_preset is not None else None
            ),
            "mastering_preset_id": resolved_mastering,
            "worker_packages": (
                list(chosen_preset.worker_packages) if chosen_preset is not None else []
            ),
            "models_root": str(self._models_root),
            "updated_at": utc_now_iso(),
        }

        if provisioned:
            state["provisioned_recipes"] = {
                result.recipe_id: result.receipt_summary() for result in provisioned
            }

        updated_project: dict[str, Any] | None = None
        with self._project_lock:
            if self._project_root is not None:
                with StudioService.open(
                    self._project_root, recipes_dir=self._recipes_dir
                ) as svc:
                    old = svc.config
                    # A general-purpose cookbook stack should retain the project's
                    # delivery format if its default targets another WoW client.
                    if (
                        resolved_mastering is None
                        or (mastering_preset_id is None and
                            get_preset(resolved_mastering).target_flavor != old.game_flavor.value)
                    ):
                        resolved_mastering = old.default_mastering_preset
                    state["mastering_preset_id"] = resolved_mastering
                    new_cfg = replace(
                        old, default_tts_provider=resolved_provider,
                        default_mastering_preset=resolved_mastering,
                    )
                    with svc.db.transaction():
                        svc.db.ensure_project(new_cfg, self._project_root)
                        save_project_config(svc.paths, new_cfg)
                        try:
                            save_cookbook_state(self._project_root, state)
                        except BaseException:
                            save_project_config(svc.paths, old)
                            raise
                    updated_project = new_cfg.to_dict()
            self._active_cookbook_state = state
            self._activation_epoch += 1

        return {
            "ok": True,
            "active_state": state,
            "project": updated_project,
        }

    # ------------------------------------------------------------------
    # Route dispatcher
    # ------------------------------------------------------------------

    def _dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        parsed = urllib.parse.urlsplit(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

        def _qstr(name: str, default: str | None = None) -> str | None:
            vals = query.get(name)
            return vals[0] if vals else default

        def _qint(name: str, default: int) -> int:
            raw = _qstr(name)
            if raw is None:
                return default
            try:
                result = int(raw)
            except ValueError as exc:
                raise ConfigError(f"Query parameter {name!r} must be an integer") from exc
            if result < 0 or result > 2**63 - 1:
                raise ConfigError(f"Query parameter {name!r} is out of range")
            return result

        # 1. Health & Diagnostics
        if method == "GET" and path == "/api/health":
            root = self.project_root
            return 200, {
                "ok": True,
                "status": "ok",
                "service": "wow-voice-remaker-api",
                "version": "0.1.0",
                "project_loaded": root is not None,
                "project_root": str(root) if root is not None else None,
            }

        if method == "GET" and path == "/api/doctor":
            report = self._run_doctor()
            hardware = HardwareProfile.from_doctor_report(report)
            return 200, {
                "ok": True,
                "doctor": report.to_dict(),
                "hardware": hardware.to_dict(),
            }

        # 2. Cookbook & Hugging Face Provisioner
        if method == "GET" and path == "/api/cookbook":
            report = self._run_doctor()
            hardware = HardwareProfile.from_doctor_report(report)

            # Optional hardware override query params for interactive preview
            sim_vram = _qstr("vram_gb")
            sim_disk = _qstr("disk_gb")
            sim_cpu = _qstr("cpu_only")
            if sim_vram is not None or sim_disk is not None or sim_cpu is not None:
                if sim_cpu and sim_cpu.lower() not in ("0", "1", "true", "false", "yes", "no"):
                    raise ConfigError("Invalid CPU-only setting")
                for capacity in (sim_vram, sim_disk):
                    if capacity is not None:
                        mb = float(capacity) * 1024
                        if not math.isfinite(mb) or mb < 0:
                            raise ConfigError("Expected finite non-negative capacities")
                cpu_only = (
                    sim_cpu.lower() in ("1", "true", "yes")
                    if sim_cpu is not None
                    else hardware.cpu_only
                )
                vram_mb = (
                    int(float(sim_vram) * 1024)
                    if sim_vram is not None and not cpu_only
                    else (None if cpu_only else hardware.vram_total_mb)
                )
                disk_gb = float(sim_disk) if sim_disk is not None else hardware.disk_free_gb
                hardware = HardwareProfile(
                    gpu_name=None if cpu_only else (hardware.gpu_name or "Simulated GPU"),
                    vram_total_mb=vram_mb,
                    vram_free_mb=vram_mb,
                    disk_free_gb=disk_gb,
                    ffmpeg_available=hardware.ffmpeg_available,
                    cpu_only=cpu_only,
                )

            registry = self._load_registry()
            presets = self._load_presets(registry)
            preset_matches = evaluate_presets_fit(
                hardware,
                presets=presets,
                registry=registry,
                models_root=self._models_root,
            )
            model_matches = evaluate_models_fit(
                hardware,
                registry=registry,
                models_root=self._models_root,
            )
            with self._project_lock:
                state = self._active_cookbook_state or load_cookbook_state(self._project_root)

            return 200, {
                "ok": True,
                "hardware": hardware.to_dict(),
                "hf_token_configured": self._is_hf_token_configured(),
                "hf_token_persistent": isinstance(self._secret_store, KeyringSecretStore),
                "models_root": str(self._models_root),
                "active_state": state,
                "presets": [m.to_dict() for m in preset_matches],
                "models": [m.to_dict() for m in model_matches],
            }

        if method == "POST" and path == "/api/cookbook/hf-token":
            clear = _boolean(body, "clear")
            raw_token = body.get("token")
            if clear or raw_token == "":
                self._secret_store.delete_secret(HF_TOKEN_SECRET_KEY)
                return 200, {"ok": True, "configured": False}
            if not isinstance(raw_token, str) or not raw_token.strip():
                raise ConfigError("Provide a non-empty 'token' string or set 'clear': true")
            cleaned = raw_token.strip()
            self._redactor.register_secret(cleaned)
            self._secret_store.set_secret(HF_TOKEN_SECRET_KEY, cleaned)
            return 200, {
                "ok": True, "configured": True,
                "persistent": isinstance(self._secret_store, KeyringSecretStore),
            }

        if method == "POST" and path == "/api/cookbook/install":
            return self._handle_cookbook_install(body)

        if method == "GET" and path == "/api/cookbook/jobs":
            with self._jobs_lock:
                jobs = [job.to_public_dict() for job in self._jobs.values()]
            return 200, {"ok": True, "jobs": jobs}

        if path.startswith("/api/cookbook/jobs/"):
            rest = path[len("/api/cookbook/jobs/") :]
            if method == "GET" and "/" not in rest:
                with self._jobs_lock:
                    job = self._jobs.get(rest)
                if job is None:
                    return 404, {"ok": False, "error": f"Unknown job id: {rest!r}"}
                return 200, {"ok": True, "job": job.to_public_dict()}
            if method == "POST" and rest.endswith("/cancel"):
                job_id = rest[: -len("/cancel")]
                with self._jobs_lock:
                    job = self._jobs.get(job_id)
                if job is None:
                    return 404, {"ok": False, "error": f"Unknown job id: {job_id!r}"}
                job.cancel_event.set()
                job.updated_at = utc_now_iso()
                return 200, {
                    "ok": True,
                    "job_id": job_id,
                    "cancel_requested": True,
                    "job": job.to_public_dict(),
                }

        if method == "POST" and path == "/api/cookbook/activate":
            res = self._activate_preset_or_provider(
                preset_id=body.get("preset_id"),
                provider_id=body.get("provider_id"),
                mastering_preset_id=body.get("mastering_preset_id"),
            )
            return 200, res

        # 3. Project Lifecycle
        if method == "POST" and path == "/api/project/init":
            return 200, self._init_project_locked(body)

        if method == "POST" and path == "/api/project/open":
            raw_root = body.get("project_root")
            if not isinstance(raw_root, str) or not raw_root.strip():
                raise ConfigError("Field 'project_root' is required")
            return 200, self._open_project_locked(raw_root.strip())

        # 4. Corpus
        if method == "GET" and path == "/api/corpus/coverage":
            res = self._with_service(
                lambda svc: {
                    "ok": True,
                    "coverage": svc.coverage_report(
                        game_flavor=_qstr("game_flavor"),
                        locale=_qstr("locale"),
                        source_id=_qstr("source_id"),
                    ).to_dict(),
                    "sources": svc.list_sources(),
                    "open_conflicts": svc.conflict_page(status="open")["conflicts"],
                }
            )
            return 200, res

        if method == "GET" and path == "/api/corpus/conflicts":
            status = _qstr("status", "open")
            page = self._with_service(
                lambda svc: svc.conflict_page(
                    status=None if status == "all" else status,
                    entity_kind=_qstr("entity_kind"),
                    game_flavor=_qstr("game_flavor"),
                    locale=_qstr("locale"),
                    limit=_qint("limit", 100),
                    offset=_qint("offset", 0),
                )
            )
            return 200, {"ok": True, **page}

        if method == "POST" and path == "/api/corpus/conflicts/resolve":
            note = _text(body, "resolution_note") if "resolution_note" in body else None
            reviewer = _text(body, "resolved_by", "studio-user")
            if "source_priority" in body:
                sources = _strings(body, "source_priority") or []
                resolved = self._with_service(
                    lambda svc: svc.resolve_conflicts_by_priority(
                        sources, reviewer, resolution_note=note
                    )
                )
            else:
                resolved = [self._with_service(
                    lambda svc: svc.resolve_conflict(
                        _text(body, "conflict_id"),
                        _text(body, "winning_source_id"),
                        reviewer,
                        resolution_note=note,
                    )
                )]
            return 200, {
                "ok": True,
                "resolved_count": len(resolved),
                "conflict_ids": [c.id for c in resolved],
            }

        if method == "GET" and path in ("/api/corpus/gaps", "/api/corpus/gaps/lines"):
            filters = {
                name: _qstr(name) for name in (
                    "game_flavor", "locale", "missing", "zone", "speaker_key", "content_type",
                    "source_id",
                )
            }
            filters |= {"limit": _qint("limit", 100), "offset": _qint("offset", 0)}
            if path.endswith("/lines"):
                result = self._with_service(lambda svc: svc.coverage_gap_lines(**filters))
            else:
                group_by = _qstr("group_by", "zone")
                result = self._with_service(
                    lambda svc: svc.coverage_gaps(group_by=group_by, **filters)
                )
            return 200, {"ok": True, **result}

        if method == "POST" and path == "/api/corpus/inspect":
            adapter_id = _text(body, "adapter_id")
            source_path = _text(body, "source_path")
            report = self._with_service(
                lambda svc: svc.inspect_corpus(
                    adapter_id,
                    source_path,
                    source_name=body.get("source_name"),
                    upstream_revision=_text(body, "upstream_revision", "local"),
                    game_flavor=body.get("game_flavor"),
                    locale=body.get("locale"),
                    license_notes=_text(
                        body, "license_notes", "Local user-supplied corpus snapshot"
                    ),
                    source_url=body.get("source_url"),
                    copyright_notes=body.get("copyright_notes"),
                    user_notes=body.get("user_notes"),
                ).to_dict()
            )
            return 200, {"ok": True, "report": report}

        if method == "POST" and path == "/api/corpus/apply":
            adapter_id = _text(body, "adapter_id")
            source_path = _text(body, "source_path")
            report = self._with_service(
                lambda svc: svc.apply_corpus(
                    adapter_id,
                    source_path,
                    source_name=body.get("source_name"),
                    upstream_revision=_text(body, "upstream_revision", "local"),
                    game_flavor=body.get("game_flavor"),
                    locale=body.get("locale"),
                    license_notes=_text(
                        body, "license_notes", "Local user-supplied corpus snapshot"
                    ),
                    source_url=body.get("source_url"),
                    copyright_notes=body.get("copyright_notes"),
                    user_notes=body.get("user_notes"),
                    copy_raw_snapshot=_boolean(body, "copy_raw_snapshot", True),
                    source_id=body.get("source_id"),
                ).to_dict()
            )
            return 200, {"ok": True, "report": report}

        # 5. Text Preparation & Utterances
        if method == "POST" and path == "/api/text/prepare":
            result = self._with_service(
                lambda svc: svc.prepare_text(
                    policy=body.get("policy"),
                    locale=body.get("locale"),
                    utterance_ids=_strings(body, "utterance_ids"),
                    use_llm=_boolean(body, "use_llm"),
                    dialect_wording=_boolean(body, "dialect_wording"),
                    auto_approve_deterministic=_boolean(body, "auto_approve_deterministic"),
                    reviewed_by=_text(body, "reviewed_by", "studio-user"),
                    max_chunk_chars=_integer(body, "max_chunk_chars", 280),
                )
            )
            return 200, {"ok": True, "result": result}

        if method == "GET" and path == "/api/utterances":
            limit = _qint("limit", 200)
            offset = _qint("offset", 0)
            content_type = _qstr("content_type")
            locale = _qstr("locale")
            rows = self._with_service(
                lambda svc: svc.list_utterances(
                    limit=limit,
                    offset=offset,
                    content_type=content_type,
                    locale=locale,
                )
            )
            return 200, {"ok": True, "utterances": rows, "count": len(rows)}

        if method == "POST" and path == "/api/utterances/edit":
            revision = self._with_service(
                lambda svc: svc.update_revision_text(
                    _text(body, "utterance_id"),
                    _text(body, "spoken_text"),
                    reviewed_by="studio-user",
                    expected_revision_id=_text(body, "revision_id"),
                    approve=False,
                )
            )
            return 200, {
                "ok": True,
                "revision_id": revision["id"],
                "approval_status": revision["approval_status"],
            }

        if method == "POST" and path == "/api/utterances/approve":
            approved = self._with_service(
                lambda svc: svc.approve_revisions(
                    _text(body, "reviewed_by", "studio-user"),
                    include_needs_review=_boolean(body, "include_needs_review"),
                    utterance_ids=_strings(body, "utterance_ids"),
                    revision_ids=_strings(body, "revision_ids"),
                )
            )
            return 200, {"ok": True, "approved_count": approved}

        # 6. Voices
        if method == "POST" and path == "/api/voices/seed":
            profiles = self._with_service(
                lambda svc: svc.seed_archetypes(
                    provider_id=body.get("provider_id"),
                    model_revision=body.get("model_revision"),
                    auto_approve=_boolean(body, "auto_approve"),
                    reviewed_by=_text(body, "reviewed_by", "studio-user"),
                )
            )
            return 200, {
                "ok": True,
                "seeded_count": len(profiles),
                "profiles": profiles,
            }

        if method == "POST" and path == "/api/voices/assign":
            resolutions = self._with_service(
                lambda svc: [r.to_dict() for r in svc.assign_voices()]
            )
            return 200, {
                "ok": True,
                "assigned_count": len(resolutions),
                "resolutions": resolutions,
            }

        if method == "GET" and path == "/api/voices/profiles":
            status = _qstr("status")
            archetype_id = _qstr("archetype_id")
            profiles = self._with_service(
                lambda svc: svc.list_voice_profiles(
                    status=status,
                    archetype_id=archetype_id,
                )
            )
            return 200, {"ok": True, "profiles": profiles, "count": len(profiles)}

        if method == "GET" and path == "/api/voices/cultures":
            overview = self._with_service(lambda svc: svc.culture_overview())
            return 200, {"ok": True, "overview": overview}

        if method == "GET" and path == "/api/voices/cultures/speaker":
            speaker_key = _qstr("speaker_key")
            if not speaker_key:
                raise ConfigError("Query parameter 'speaker_key' is required")
            speaker = self._with_service(lambda svc: svc.explain_culture(speaker_key))
            return 200, {"ok": True, "speaker": speaker}

        if method == "POST" and path == "/api/voices/cultures/seed":
            report = self._with_service(
                lambda svc: svc.seed_cultures(
                    cultures=_strings(body, "cultures"),
                    used_only=_boolean(body, "used_only"),
                    use_shipped=_boolean(body, "use_shipped"),
                    provider_id=body.get("provider_id"),
                    model_revision=body.get("model_revision"),
                    reviewed_by=_text(body, "reviewed_by", "studio-user"),
                    preview=_boolean(body, "preview"),
                )
            )
            return 200, {"ok": True, "report": report}

        if method == "POST" and path == "/api/voices/cultures/speech":
            report = self._with_service(
                lambda svc: svc.set_culture_speech(
                    _text(body, "culture_id"),
                    accent=_text(body, "accent") if "accent" in body else None,
                    rhythm=_text(body, "rhythm") if "rhythm" in body else None,
                    source=_text(body, "source") if "source" in body else None,
                    preview=_boolean(body, "preview"),
                )
            )
            return 200, {"ok": True, "report": report}

        if method == "POST" and path == "/api/voices/accent":
            matches = body.get("matches")
            if matches is not None:
                matches = _boolean(body, "matches")
            check = self._with_service(
                lambda svc: svc.review_voice_accent(
                    _text(body, "slug"),
                    _text(body, "status"),
                    checked_by=_text(body, "checked_by"),
                    matches=matches,
                    note=_text(body, "note") if body.get("note") else "",
                )
            )
            return 200, {"ok": True, "check": check}

        if method == "POST" and path == "/api/voices/approve":
            profile = self._with_service(
                lambda svc: svc.approve_voice_profile(
                    _text(body, "profile_id"), _text(body, "reviewed_by")
                )
            )
            return 200, {"ok": True, "profile": profile}

        # 7. Render Queue
        if method == "GET" and path == "/api/queue/status":
            res = self._with_service(
                lambda svc: {
                    "ok": True,
                    "status": svc.queue_status().to_dict(),
                    "jobs": svc.list_render_jobs(state=_qstr("state")),
                }
            )
            return 200, res

        if method == "POST" and path == "/api/queue/build":
            if "generation_params" in body and not isinstance(body["generation_params"], dict):
                raise ConfigError("Field 'generation_params' must be a JSON object")
            report = self._with_service(
                lambda svc: svc.build_render_queue(
                    provider_id=body.get("provider_id"),
                    model_revision=body.get("model_revision"),
                    mastering_preset_id=body.get("mastering_preset_id"),
                    generation_params=body.get("generation_params"),
                    max_attempts=_integer(body, "max_attempts", 3),
                    only_approved_revisions=_boolean(body, "only_approved_revisions"),
                    skip_progress=_boolean(body, "skip_progress"),
                ).to_dict()
            )
            return 200, {"ok": True, "report": report}

        if method == "POST" and path == "/api/queue/run":
            max_workers = body.get("max_workers")
            use_subprocess = _boolean(body, "use_subprocess", True)
            if not use_subprocess and max_workers is not None and (
                type(max_workers) is not int or max_workers != 1
            ):
                raise ValueError("In-process synthesis requires max_workers=1")
            batch_size = _integer(body, "batch_size", 16)
            max_jobs = _optional_limit(body, "max_jobs")
            if use_subprocess:
                report = self._with_service(
                    lambda svc: svc.run_render_queue_subprocess(
                        models_root=self._models_root,
                        max_workers=max_workers,
                        batch_size=batch_size,
                        max_jobs=max_jobs,
                    ).to_dict()
                )
            else:
                report = self._with_service(
                    lambda svc: svc.run_render_queue(
                        tts_provider=SyntheticTTSProvider(),
                        batch_size=batch_size,
                        max_jobs=max_jobs,
                    ).to_dict()
                )
            return 200, {"ok": True, "report": report}

        # 8. Audio Mastering & QC
        if method == "POST" and path == "/api/audio/master":
            result = self._with_service(
                lambda svc: svc.master_succeeded_jobs(
                    preset_id=body.get("preset_id"),
                    job_ids=_strings(body, "job_ids"),
                    force_remaster=_boolean(body, "force_remaster"),
                    keep_pace=_boolean(body, "keep_pace"),
                    max_workers=body.get("max_workers"),
                )
            )
            return 200, {"ok": True, "result": result}

        if method == "POST" and path == "/api/qc/run":
            result = self._with_service(
                lambda svc: svc.run_qc(
                    use_local_asr=_boolean(body, "use_local_asr"),
                    models_root=self._models_root,
                    watchlist=_strings(body, "watchlist") or (),
                    artifact_ids=_strings(body, "artifact_ids"),
                    include_already_checked=_boolean(body, "include_already_checked"),
                    max_workers=body.get("max_workers"),
                )
            )
            return 200, {"ok": True, "result": result}

        if method == "GET" and path == "/api/qc/results":
            rows = self._with_service(
                lambda svc: svc.list_qc_results(
                    artifact_id=_qstr("artifact_id"),
                    qc_status=_qstr("qc_status"),
                )
            )
            return 200, {"ok": True, "results": rows, "count": len(rows)}

        if method == "POST" and path == "/api/qc/approve-passing":
            result = self._with_service(
                lambda svc: svc.approve_passing_artifacts(
                    _text(body, "reviewed_by", "studio-user"),
                    allow_warning=_boolean(body, "allow_warning", True),
                )
            )
            return 200, {"ok": True, "result": result}

        # 9. Exports
        if method == "GET" and path == "/api/exports":
            exports = self._with_service(lambda svc: svc.list_exports())
            return 200, {"ok": True, "exports": exports, "count": len(exports)}

        if method == "POST" and path == "/api/export/build":
            build = self._with_service(
                lambda svc: svc.build_export(
                    adapter_id=body.get("adapter_id"),
                    locale=body.get("locale"),
                    allow_partial=_boolean(body, "allow_partial"),
                    max_package_bytes=_optional_limit(body, "max_package_bytes"),
                    known_limitations=_strings(body, "known_limitations") or (),
                    max_module_clips=_optional_limit(body, "max_module_clips"),
                    max_module_audio_bytes=_optional_limit(body, "max_module_audio_bytes"),
                )
            )
            return 200, {"ok": True, "build": build}

        if method == "POST" and path == "/api/export/package":
            build_id = _text(body, "build_id")
            raw_out = _text(body, "out_zip") if "out_zip" in body else None

            def _pkg(svc: StudioService) -> str:
                out_path = (
                    Path(raw_out).expanduser()
                    if raw_out
                    else svc.paths.exports_dir / f"{build_id}.zip"
                )
                return str(
                    svc.package_export(
                        build_id,
                        out_path,
                        max_package_bytes=_optional_limit(body, "max_package_bytes"),
                    )
                )

            zip_path = self._with_service(_pkg)
            return 200, {"ok": True, "build_id": build_id, "zip_path": zip_path}

        if method == "POST" and path == "/api/export/install":
            build_id = _text(body, "build_id")
            addons_dir = _text(body, "addons_dir")
            receipt = self._with_service(
                lambda svc: svc.install_export(
                    build_id,
                    addons_dir,
                    use_symlink=_boolean(body, "use_symlink"),
                    max_package_bytes=_optional_limit(body, "max_package_bytes"),
                ).to_dict()
            )
            return 200, {"ok": True, "receipt": receipt}

        return 404, {"ok": False, "error": f"Route not found: {method} {path}"}

    def _handle_cookbook_install(self, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        preset_id = body.get("preset_id")
        recipe_id = body.get("recipe_id")
        recipe_ids_raw = _strings(body, "recipe_ids")
        license_accepted = _boolean(body, "license_accepted")
        remote_code_acknowledged = _boolean(body, "remote_code_acknowledged")
        activate = _boolean(body, "activate", True)
        dry_run = _boolean(body, "dry_run")
        with self._project_lock:
            activation_epoch = self._activation_epoch

        registry = self._load_registry()
        presets = self._load_presets(registry)
        by_preset = {p.id: p for p in presets}
        provisioner = self._build_provisioner(registry)

        if recipe_ids_raw is not None:
            if not recipe_ids_raw:
                raise ConfigError("recipe_ids must be a non-empty list of recipe IDs")
            recipe_ids_raw = list(dict.fromkeys(r.strip() for r in recipe_ids_raw))
        if recipe_id is not None and (preset_id is not None or recipe_ids_raw is not None):
            raise ConfigError("Choose one recipe or a preset or list of recipes")
        target_preset = None
        if isinstance(preset_id, str) and preset_id.strip():
            pid = preset_id.strip()
            if pid not in by_preset:
                raise KeyError(f"Unknown cookbook preset id: {pid!r}")
            target_preset = by_preset[pid]
            target_ids = tuple(recipe_ids_raw or target_preset.recipe_ids())
            required = set(target_preset.recipe_ids())
            if not set(target_ids) <= required:
                raise ConfigError("The selection includes recipes outside the preset")
            if activate and not dry_run and set(target_ids) != required:
                raise ConfigError("Install the complete preset to activate it")
        elif isinstance(recipe_id, str) and recipe_id.strip():
            target_ids = (recipe_id.strip(),)
        elif recipe_ids_raw:
            target_ids = tuple(recipe_ids_raw)
        else:
            raise ConfigError("Provide 'preset_id', 'recipe_id', or 'recipe_ids'")

        # Synchronously validate recipe existence & mandatory license gate BEFORE queueing
        target_recipes = [registry.get(rid) for rid in target_ids]
        for recipe in target_recipes:
            provisioner.validate_license_gate(
                recipe,
                license_accepted=license_accepted,
                remote_code_acknowledged=remote_code_acknowledged,
            )

        job_id = f"cbjob-{uuid.uuid4().hex[:12]}"
        job = _ProvisionJobRecord(
            job_id=job_id,
            preset_id=target_preset.id if target_preset is not None else None,
            recipe_ids=target_ids,
            status="queued",
            progress={
                "recipe_id": target_ids[0],
                "current_file": "",
                "files_done": 0,
                "files_total": 0,
                "bytes_done": 0,
                "bytes_total": 0,
                "percent": 0.0,
                "status": "queued",
            },
        )

        def _on_progress(prog: DownloadProgress) -> None:
            with self._jobs_lock:
                job.progress = prog.to_dict()
                job.updated_at = utc_now_iso()

        def _runner() -> None:
            with self._jobs_lock:
                job.status = "running"
                job.updated_at = utc_now_iso()
            try:
                if job.cancel_event.is_set():
                    raise DownloadCancelledError("Provisioning cancelled")
                if target_preset is not None:
                    preset_res = provisioner.provision_cookbook_preset(
                        target_preset,
                        presets=presets,
                        # Only the activation step may change project files.
                        project_root=None,
                        selected_recipe_ids=target_ids,
                        license_accepted=license_accepted,
                        remote_code_acknowledged=remote_code_acknowledged,
                        dry_run=dry_run,
                        progress_callback=_on_progress,
                        cancel_event=job.cancel_event,
                    )
                    result_payload = preset_res.to_dict()
                    if activate and not dry_run:
                        with self._project_lock:
                            if job.cancel_event.is_set():
                                raise DownloadCancelledError("Provisioning cancelled")
                            if any(r.external_runtime_note for r in preset_res.results):
                                result_payload["activation_skipped"] = (
                                    "An external runtime still needs setup"
                                )
                            elif activation_epoch == self._activation_epoch:
                                act = self._activate_preset_or_provider(
                                    preset_id=target_preset.id, provisioned=preset_res.results
                                )
                                result_payload["activated"] = act["active_state"]
                                result_payload["project"] = act["project"]
                                if self._project_root is not None:
                                    result_payload["cookbook_state_path"] = str(
                                        self._project_root / "cookbook_state.json"
                                    )
                            else:
                                result_payload["activation_skipped"] = (
                                    "Workspace or preset selection changed during installation"
                                )
                else:
                    results = [
                        provisioner.provision_recipe(
                            rid,
                            license_accepted=license_accepted,
                            remote_code_acknowledged=remote_code_acknowledged,
                            dry_run=dry_run,
                            progress_callback=_on_progress,
                            cancel_event=job.cancel_event,
                        ).to_dict()
                        for rid in target_ids
                    ]
                    result_payload = {"results": results, "dry_run": dry_run}

                with self._jobs_lock:
                    job.status = "completed"
                    job.result = result_payload
                    job.progress["percent"] = 100.0
                    job.progress["status"] = "completed"
                    job.updated_at = utc_now_iso()
            except DownloadCancelledError as exc:
                with self._jobs_lock:
                    job.status = "cancelled"
                    job.error = self._redactor.redact_text(str(exc))
                    job.progress["status"] = "cancelled"
                    job.updated_at = utc_now_iso()
            except Exception as exc:
                safe_err = self._redactor.redact_text(str(exc))
                with self._jobs_lock:
                    job.status = "failed"
                    job.error = safe_err
                    job.progress["status"] = "failed"
                    job.updated_at = utc_now_iso()

        worker = threading.Thread(
            target=_runner,
            daemon=True,
            name=f"cookbook-job-{job_id}",
        )
        job.thread = worker
        with self._project_lock, self._jobs_lock:
            if any(
                other.status in ("queued", "running")
                and not set(target_ids).isdisjoint(other.recipe_ids)
                for other in self._jobs.values()
            ):
                raise ConfigError("A download for a selected model is already running")
            if (
                activate and not dry_run and target_preset is not None
                and self._activation_epoch == activation_epoch
            ):
                self._activation_epoch += 1
                activation_epoch = self._activation_epoch
            self._jobs[job_id] = job
            try:
                worker.start()
            except BaseException:
                self._jobs.pop(job_id)
                raise

        return 202, {
            "ok": True,
            "job_id": job_id,
            "status": job.status,
            "job": job.to_public_dict(),
        }

    # ------------------------------------------------------------------
    # HTTP server lifecycle
    # ------------------------------------------------------------------

    def _build_handler_cls(self) -> type[http.server.BaseHTTPRequestHandler]:
        api = self

        class _StudioRequestHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                msg = api._redactor.redact_text(format % args)
                api._logger.debug("HTTP %s", msg)

            def _apply_cors_headers(self) -> bool:
                origin = self.headers.get("Origin")
                if not _is_allowed_origin(origin):
                    return False
                if origin:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                    self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                return True

            def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status_code)
                self._apply_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self, clean_path: str) -> bool:
                if clean_path == "/api/health":
                    return True
                header = self.headers.get("Authorization", "")
                if not header.startswith("Bearer "):
                    return False
                supplied = header[len("Bearer ") :].strip()
                return hmac.compare_digest(supplied.encode("utf-8"), api.token.encode("utf-8"))

            def _read_json_body(self) -> dict[str, Any]:
                lengths = self.headers.get_all("Content-Length", ["0"])
                if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
                    raise ConfigError("Expected one request body with a known length")
                length_raw = lengths[0].strip()
                if not length_raw.isascii() or not length_raw.isdecimal():
                    raise ConfigError("Invalid Content-Length header")
                length = int(length_raw)
                if length > _MAX_REQUEST_BODY_BYTES:
                    raise ConfigError("Request body exceeds allowed size limit")
                if length == 0:
                    return {}
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ConfigError("Incomplete JSON request body")
                try:
                    parsed = strict_json_loads(raw.decode("utf-8"))
                except (ValueError, RecursionError) as exc:
                    raise ConfigError("Malformed or ambiguous JSON request body") from exc
                if not isinstance(parsed, dict):
                    raise ConfigError("JSON request body must be an object")
                return parsed

            def _handle_request(self, method: str) -> None:
                origin = self.headers.get("Origin")
                if origin and not _is_allowed_origin(origin):
                    self._send_json(
                        403,
                        {
                            "ok": False,
                            "error": "Forbidden cross-origin request",
                            "code": "FORBIDDEN_ORIGIN",
                        },
                    )
                    return

                clean_path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
                if not self._check_auth(clean_path):
                    self._send_json(
                        401,
                        {
                            "ok": False,
                            "error": "Missing or invalid Bearer token",
                            "code": "UNAUTHORIZED",
                        },
                    )
                    return

                try:
                    body = self._read_json_body() if method == "POST" else {}
                    status_code, payload = api._dispatch(method, self.path, body)
                except ProvenanceError as exc:
                    status_code = 403
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "LICENSE_NOT_ACCEPTED",
                    }
                except SecurityError as exc:
                    status_code = 403
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "SECURITY_ERROR",
                    }
                except (ConfigError, RecipeValidationError, ValueError) as exc:
                    status_code = 400
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "BAD_REQUEST",
                    }
                except KeyError as exc:
                    status_code = 404
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "NOT_FOUND",
                    }
                except ExportValidationError as exc:
                    status_code = 422
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "EXPORT_VALIDATION_FAILED",
                        "error_codes": list(exc.error_codes),
                    }
                except RemakerError as exc:
                    status_code = 400
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "REMAKER_ERROR",
                    }
                except Exception as exc:
                    status_code = 500
                    payload = {
                        "ok": False,
                        "error": api._redactor.redact_text(str(exc)),
                        "code": "INTERNAL_ERROR",
                    }

                self._send_json(status_code, payload)

            def do_OPTIONS(self) -> None:  # noqa: N802
                origin = self.headers.get("Origin")
                if origin and not _is_allowed_origin(origin):
                    self._send_json(403, {"ok": False, "error": "Forbidden origin"})
                    return
                self.send_response(204)
                self._apply_cors_headers()
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                self._handle_request("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle_request("POST")

        return _StudioRequestHandler

    def bind(self) -> None:
        """Bind the underlying loopback ThreadingHTTPServer without blocking."""
        if self._httpd is not None:
            return
        self._logger.addFilter(self._redactor)
        httpd = http.server.ThreadingHTTPServer(
            (self._host, self._requested_port),
            self._build_handler_cls(),
        )
        httpd.daemon_threads = True
        self._httpd = httpd

    def start(self) -> StudioAPIServer:
        """Start serving in a background daemon thread and return self."""
        self.bind()
        assert self._httpd is not None
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name="wow-voice-remaker-api",
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve HTTP requests on the calling thread until `shutdown()` is invoked."""
        self.bind()
        assert self._httpd is not None
        self._serving_foreground = True
        try:
            self._httpd.serve_forever(poll_interval=0.1)
        finally:
            self._serving_foreground = False

    def shutdown(self) -> None:
        """Stop HTTP server, cancel any in-flight provisioning jobs, and close sockets."""
        with self._jobs_lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.cancel_event.set()
        for job in jobs:
            if job.thread is not None and job.thread.is_alive():
                job.thread.join(timeout=2.0)

        if self._httpd is not None:
            # BaseServer.shutdown waits for serve_forever, which bind alone never runs.
            if self._serving_foreground or (self._thread and self._thread.is_alive()):
                self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._logger.removeFilter(self._redactor)

    def bootstrap_payload(self) -> dict[str, Any]:
        """Return the deterministic JSON bootstrap payload read by Electron `main.js`."""
        return {
            "status": "ready",
            "host": self.host,
            "port": self.port,
            "token": self.token,
        }

    def __enter__(self) -> StudioAPIServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wow-voice-remaker-api",
        description="Local-only loopback JSON API server for WOW Voice Remaker desktop studio.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host (must be 127.0.0.1 or localhost).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback port (0 = ephemeral OS-assigned port).",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="Optional existing project workspace root to open on startup.",
    )
    parser.add_argument(
        "--models-root",
        default=None,
        help="Optional directory for downloaded model weights.",
    )
    parser.add_argument(
        "--recipes-dir",
        default=None,
        help="Optional recipes directory override.",
    )
    parser.add_argument(
        "--hf-base-url",
        default=DEFAULT_HF_HUB_BASE_URL,
        help="Hugging Face Hub base URL (defaults to https://huggingface.co).",
    )
    return parser


def run_server(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint spawning `StudioAPIServer` and emitting the ready JSON bootstrap line."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    server = StudioAPIServer(
        host=args.host,
        port=args.port,
        project_root=args.project,
        models_root=args.models_root,
        recipes_dir=args.recipes_dir,
        hf_hub_base_url=args.hf_base_url,
    )
    server.start()

    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (OSError, ValueError):
                pass

    print(
        json.dumps(server.bootstrap_payload(), separators=(",", ":"), ensure_ascii=False),
        flush=True,
    )

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_server(sys.argv[1:]))


__all__ = ["StudioAPIServer", "run_server"]
