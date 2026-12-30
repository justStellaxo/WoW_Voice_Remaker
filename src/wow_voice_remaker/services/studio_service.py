"""Shared GUI-free `StudioService` application facade for CLI and desktop workflows."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import AudioMasteringPipeline, FFmpegTools, MasteringResult
from wow_voice_remaker.audio.presets import MasteringPreset, get_preset
from wow_voice_remaker.config import (
    ProjectPaths,
    build_project_config,
    cpu_worker_count,
    find_repo_root,
    load_project_config,
    parse_project_config,
    run_doctor,
    save_project_config,
)
from wow_voice_remaker.corpus import (
    ApplyReport,
    ConflictRecord,
    CorpusImportEngine,
    CoverageReport,
    ImportSourceMeta,
    InspectReport,
    apply_source_priority,
    conflict_page,
    coverage_gaps,
    gap_lines,
    generate_coverage_report,
    import_display_model_map,
    list_conflicts,
    resolve_conflict,
    resolve_npc_race_sex_from_display_models,
)
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    AssignmentScope,
    ConfigError,
    CreationMethod,
    DeliveryPlan,
    DoctorReport,
    DynamicVarPolicy,
    ExportValidationError,
    GameFlavor,
    JobState,
    ModelRecipe,
    ModelTask,
    ModelTier,
    ProfileStatus,
    ProjectConfig,
    QCStatus,
    RemakerError,
    canonical_json,
    sha256_file,
    sha256_text,
    strict_json_object,
    utc_now_iso,
)
from wow_voice_remaker.eval.bakeoff import (
    DEFAULT_BAKEOFF_SEEDS,
    BakeoffReport,
    BakeoffRunner,
)
from wow_voice_remaker.export import (
    InstallReceipt,
    StagingValidator,
    ValidationReport,
    default_adapter_id_for_flavor,
    get_export_adapter,
    install_addon_module,
    package_export_zip,
    query_approved_export_records,
)
from wow_voice_remaker.export.bundle import write_bundle
from wow_voice_remaker.export.manifest import approvals_still_current
from wow_voice_remaker.export.player_probe import probe_player
from wow_voice_remaker.export.split import (
    MANIFEST_PATH,
    load_manifest,
    module_dirs,
    staged_digest,
)
from wow_voice_remaker.providers.contracts import (
    ASRProvider,
    DesignVoiceRequest,
    DesignVoiceResult,
    TextProvider,
    TTSProvider,
)
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.providers.text_openai import local_glimmer_provider
from wow_voice_remaker.qc.acoustic_report import build_acoustic_report
from wow_voice_remaker.qc.pace import tempo_for_pace
from wow_voice_remaker.qc.pipeline import QCPipeline
from wow_voice_remaker.qc.signal_qc import (
    QC_DECODE_FAILED,
    QC_HASH_MISMATCH,
    SignalQCAnalyzer,
    SignalQCReport,
)
from wow_voice_remaker.qc.text_qc import TextQCAnalyzer, TextQCReport, recognition_mode
from wow_voice_remaker.queue.cache_key import normalize_generation_params, revision_cache_key
from wow_voice_remaker.queue.manager import (
    QueueBuildReport,
    QueueRunReport,
    QueueStatusSummary,
    RenderQueueManager,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.services.carry_over import carry_over
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.text.llm_reviser import LLMReviser
from wow_voice_remaker.text.normalizer import TextPreparationService
from wow_voice_remaker.text.pronunciation import PronunciationDictionary, PronunciationEntry
from wow_voice_remaker.text.wow_tokens import analyze_tokens
from wow_voice_remaker.voices.assignment import AssignmentResolution, AssignmentResolver
from wow_voice_remaker.voices.culture_casting import CultureCasting
from wow_voice_remaker.voices.cultures import CATALOG_FILE
from wow_voice_remaker.voices.delivery import SELECTED_ANCHOR_JOIN
from wow_voice_remaker.voices.invalidation import InvalidationPlanner
from wow_voice_remaker.voices.recordings import attach_recording
from wow_voice_remaker.voices.registry import VoiceRegistry, load_archetypes_catalog
from wow_voice_remaker.workers.local_models import local_asr_session, local_tts_session, worker_spec
from wow_voice_remaker.workers.supervisor import SubprocessTTSProvider, WorkerSupervisor


class StudioService:
    """High-level workspace service facade shared by the CLI and PySide6 GUI.

    Contains zero GUI dependencies and owns all database, queue, mastering, QC,
    export, validation, packaging, installation, and bake-off orchestration.
    """

    def __init__(
        self,
        project_root: Path | str,
        *,
        config: ProjectConfig | None = None,
        recipes_dir: Path | str | None = None,
    ) -> None:
        self._paths = ProjectPaths.from_root(project_root)
        self._recipes_dir = Path(recipes_dir).expanduser().resolve() if recipes_dir else None
        self._recipe_registry: RecipeRegistry | None = None
        self._db = ProjectDatabase(self._paths.db_path)
        self._artifact_store = ArtifactStore(self._paths.data_dir)
        self._config: ProjectConfig | None = config
        self._closed = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @classmethod
    def init_project(
        cls,
        project_root: Path | str,
        config: ProjectConfig | None = None,
        *,
        name: str | None = None,
        game_flavor: GameFlavor | str = GameFlavor.CLASSIC_ERA,
        locale: str = "enUS",
        dynamic_var_policy: DynamicVarPolicy | str = DynamicVarPolicy.STRICT_NEUTRAL,
        default_tts_provider: str = "synthetic-tts-local",
        default_mastering_preset: str | None = None,
        recipes_dir: Path | str | None = None,
    ) -> StudioService:
        """Create workspace directories, write `project.json`, migrate SQLite, and open service."""
        paths = ProjectPaths.from_root(project_root)
        paths.require_new_workspace()
        resolved_config = parse_project_config(config.to_dict()) if config is not None else None
        if resolved_config is None:
            resolved_config = build_project_config(
                name=name or paths.root.name or "wow-voice-project",
                game_flavor=game_flavor,
                locale=locale,
                dynamic_var_policy=dynamic_var_policy,
                default_tts_provider=default_tts_provider,
                default_mastering_preset=default_mastering_preset,
            )

        paths.ensure_directories()
        service = cls(paths.root, config=resolved_config, recipes_dir=recipes_dir)
        try:
            service._db.migrate()
            with service._db.transaction():
                service._db.resolve_workspace_config(resolved_config)
                service._db.ensure_project(resolved_config, paths.root)
                save_project_config(paths, resolved_config, create_only=True)
            return service
        except BaseException as exc:
            service.close()
            if isinstance(exc, sqlite3.Error):
                raise ConfigError(f"Cannot open the project database. {exc}") from exc
            raise

    @classmethod
    def open(
        cls,
        project_root: Path | str,
        *,
        recipes_dir: Path | str | None = None,
    ) -> StudioService:
        """Open an existing workspace, run pending forward migrations, and load config."""
        paths = ProjectPaths.from_root(project_root)
        if not paths.root.is_dir():
            raise ConfigError(f"Project workspace directory not found: {paths.root}")
        service = cls(paths.root, recipes_dir=recipes_dir)
        try:
            service._load_workspace()
            return service
        except BaseException as exc:
            service.close()
            if isinstance(exc, sqlite3.Error):
                raise ConfigError(f"Cannot open the project database. {exc}") from exc
            raise

    def _load_workspace(self) -> None:
        paths = self._paths
        supplied = load_project_config(paths) if paths.config_path.exists() else None
        if supplied is None and not paths.db_path.is_file():
            raise ConfigError(f"No project.json or project database at {paths.root}")
        if supplied is None and "project" not in self._db.list_tables():
            raise ConfigError("Database has no project record to recover")
        self._db.check_workspace_identity(supplied)
        self._db.migrate()
        with self._db.transaction():
            cfg = self._db.resolve_workspace_config(supplied)
            if cfg is None:
                raise ConfigError("Project configuration and database record are missing")
            paths.ensure_directories()
            self._db.ensure_project(cfg, paths.root)
            if supplied is None:
                save_project_config(paths, cfg, create_only=True)
        self._config = cfg

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        if not self._closed:
            self._db.close()
            self._closed = True

    def __enter__(self) -> StudioService:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RemakerError("StudioService has been closed")
        if self._config is None:
            try:
                self._load_workspace()
            except BaseException:
                self._db.close()
                raise

    @property
    def paths(self) -> ProjectPaths:
        return self._paths

    @property
    def config(self) -> ProjectConfig:
        self._ensure_open()
        assert self._config is not None
        return self._config

    @property
    def project_id(self) -> str:
        return self.config.project_id

    @property
    def db(self) -> ProjectDatabase:
        self._ensure_open()
        return self._db

    @property
    def artifact_store(self) -> ArtifactStore:
        return self._artifact_store

    @property
    def recipe_registry(self) -> RecipeRegistry:
        if self._recipe_registry is None:
            if self._recipes_dir is not None:
                self._recipe_registry = RecipeRegistry.load_from_file(
                    self._recipes_dir / "models.json"
                )
            else:
                self._recipe_registry = RecipeRegistry.load_default()
        return self._recipe_registry

    # ------------------------------------------------------------------
    # Diagnostics & model recipes
    # ------------------------------------------------------------------

    def doctor(self, *, extra_wow_roots: Iterable[Path | str] = ()) -> DoctorReport:
        """Run system readiness diagnostics anchored to this project workspace."""
        return run_doctor(project_root=self._paths.root, extra_wow_roots=extra_wow_roots)

    def list_models(
        self,
        task: ModelTask | str | None = None,
        tier: ModelTier | str | None = None,
    ) -> tuple[ModelRecipe, ...]:
        """List validated model recipes optionally filtered by task and tier."""
        return self.recipe_registry.list_recipes(task=task, tier=tier)

    def get_recipe(self, recipe_id: str) -> ModelRecipe:
        """Return a single validated model recipe by exact ID."""
        return self.recipe_registry.get(recipe_id)

    # ------------------------------------------------------------------
    # Corpus import, reconciliation, display models, and coverage
    # ------------------------------------------------------------------

    def _build_import_meta(
        self,
        *,
        adapter_id: str,
        source_path: Path | str,
        source_name: str | None,
        upstream_revision: str,
        game_flavor: GameFlavor | str | None,
        locale: str | None,
        license_notes: str,
        source_url: str | None,
        copyright_notes: str | None,
        user_notes: str | None,
    ) -> ImportSourceMeta:
        cfg = self.config
        resolved_flavor = (
            cfg.game_flavor
            if game_flavor is None
            else (game_flavor if isinstance(game_flavor, GameFlavor) else GameFlavor(game_flavor))
        )
        resolved_locale = (locale or cfg.locale).strip()
        resolved_name = (source_name or Path(source_path).stem).strip()
        return ImportSourceMeta(
            adapter_id=adapter_id,
            source_name=resolved_name,
            upstream_revision=upstream_revision,
            game_flavor=resolved_flavor,
            locale=resolved_locale,
            license_notes=license_notes,
            source_url=source_url,
            copyright_notes=copyright_notes,
            user_notes=user_notes,
        )

    def inspect_corpus(
        self,
        adapter_id: str,
        source_path: Path | str,
        *,
        source_name: str | None = None,
        upstream_revision: str = "local",
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        license_notes: str = "Local user-supplied corpus snapshot",
        source_url: str | None = None,
        copyright_notes: str | None = None,
        user_notes: str | None = None,
    ) -> InspectReport:
        """Run read-only phase-1 corpus inspection with strictly zero DB writes."""
        meta = self._build_import_meta(
            adapter_id=adapter_id,
            source_path=source_path,
            source_name=source_name,
            upstream_revision=upstream_revision,
            game_flavor=game_flavor,
            locale=locale,
            license_notes=license_notes,
            source_url=source_url,
            copyright_notes=copyright_notes,
            user_notes=user_notes,
        )
        engine = CorpusImportEngine(
            self.db,
            self.project_id,
            artifact_store=self._artifact_store,
        )
        return engine.inspect(adapter_id, source_path, meta)

    def apply_corpus(
        self,
        adapter_id: str,
        source_path: Path | str,
        *,
        source_name: str | None = None,
        upstream_revision: str = "local",
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        license_notes: str = "Local user-supplied corpus snapshot",
        source_url: str | None = None,
        copyright_notes: str | None = None,
        user_notes: str | None = None,
        copy_raw_snapshot: bool = True,
        source_id: str | None = None,
    ) -> ApplyReport:
        """Apply a corpus snapshot transactionally with full provenance & conflict recording."""
        meta = self._build_import_meta(
            adapter_id=adapter_id,
            source_path=source_path,
            source_name=source_name,
            upstream_revision=upstream_revision,
            game_flavor=game_flavor,
            locale=locale,
            license_notes=license_notes,
            source_url=source_url,
            copyright_notes=copyright_notes,
            user_notes=user_notes,
        )
        engine = CorpusImportEngine(
            self.db,
            self.project_id,
            artifact_store=self._artifact_store,
        )
        return engine.apply(
            adapter_id,
            source_path,
            meta,
            copy_raw_snapshot=copy_raw_snapshot,
            source_id=source_id,
        )

    def list_sources(self) -> list[dict[str, Any]]:
        """List all imported `corpus_source` snapshots for this project."""
        rows = self.db.fetchall(
            """
            SELECT * FROM corpus_source
            WHERE project_id = ?
            ORDER BY imported_at ASC, rowid ASC
            """,
            (self.project_id,),
        )
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["stats"] = json.loads(str(item["stats_json"])) if item["stats_json"] else {}
            except json.JSONDecodeError:
                item["stats"] = {}
            result.append(item)
        return result

    def list_conflicts(
        self,
        *,
        status: str | None = "open",
        entity_kind: str | None = None,
    ) -> list[ConflictRecord]:
        """List reconciliation conflicts for this project."""
        return list_conflicts(
            self.db,
            self.project_id,
            status=status,
            entity_kind=entity_kind,
        )

    def resolve_conflict(
        self,
        conflict_id: str,
        winning_source_id: str,
        resolved_by: str,
        *,
        resolution_note: str | None = None,
    ) -> ConflictRecord:
        """Resolve an open reconciliation conflict by choosing the authoritative source."""
        return resolve_conflict(
            self.db,
            conflict_id,
            winning_source_id,
            resolved_by,
            resolution_note=resolution_note,
            project_id=self.project_id,
        )

    def conflict_page(self, **filters: Any) -> dict[str, Any]:
        """Return one page of conflicts with speaker and source names for review."""
        return conflict_page(self.db, self.project_id, **filters)

    def resolve_conflicts_by_priority(
        self,
        source_priority: Sequence[str],
        resolved_by: str,
        *,
        resolution_note: str | None = None,
    ) -> list[ConflictRecord]:
        """Resolve every open conflict between the listed sources, best source first."""
        known = {str(source["id"]) for source in self.list_sources()}
        unknown = [source for source in source_priority if source not in known]
        if len(set(source_priority)) < 2 or unknown:
            raise ConfigError(
                f"Unknown corpus source: {unknown[0]!r}" if unknown
                else "List at least two different corpus sources, best source first"
            )
        return apply_source_priority(
            self.db, self.project_id, source_priority, resolved_by,
            resolution_note=resolution_note,
        )

    def _gap_scope(self, filters: Mapping[str, Any]) -> dict[str, Any]:
        """Apply the project defaults and the delivery preset of the matching client."""
        flavor = GameFlavor(filters.get("game_flavor") or self.config.game_flavor)
        spec = get_export_adapter(default_adapter_id_for_flavor(flavor)).spec
        return {
            **filters,
            "game_flavor": flavor,
            "locale": filters.get("locale") or self.config.locale,
            "preset_id": spec.required_preset_id,
        }

    def coverage_gaps(self, **filters: Any) -> dict[str, Any]:
        """Count missing speakers, voices, scripts and audio per zone, NPC, type or source."""
        return coverage_gaps(self.db, self.project_id, **self._gap_scope(filters))

    def coverage_gap_lines(self, **filters: Any) -> dict[str, Any]:
        """Return one page of incomplete lines matching the same filters."""
        return gap_lines(self.db, self.project_id, **self._gap_scope(filters))

    def coverage_report(
        self,
        *,
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        source_id: str | None = None,
    ) -> CoverageReport:
        """Compute full corpus/revision/voice/render/conflict coverage report."""
        return generate_coverage_report(
            self.db,
            self.project_id,
            game_flavor=game_flavor if game_flavor is not None else self.config.game_flavor,
            locale=locale if locale is not None else self.config.locale,
            source_id=source_id,
        )

    def carry_over(
        self,
        source_flavor: GameFlavor | str,
        target_flavor: GameFlavor | str | None = None,
        *,
        locale: str | None = None,
        apply: bool = False,
    ) -> dict[str, Any]:
        """Reuse reviewed lines of another game version in this project. A preview by default."""
        target = GameFlavor(target_flavor or self.config.game_flavor)
        spec = get_export_adapter(default_adapter_id_for_flavor(target)).spec
        return carry_over(
            self.db, self.project_id,
            source_flavor=GameFlavor(source_flavor), target_flavor=target,
            locale=locale or self.config.locale,
            target_preset=get_preset(spec.required_preset_id), apply=apply,
        )

    def import_display_model_map(
        self,
        map_path: Path | str,
        *,
        map_version: str | None = None,
        game_flavor: GameFlavor | str | None = None,
        resolve_npcs: bool = True,
    ) -> dict[str, Any]:
        """Import a versioned display_id -> race/sex map and optionally enrich NPCs."""
        import_rep = import_display_model_map(
            self.db,
            self.project_id,
            map_path,
            map_version=map_version,
            game_flavor=game_flavor,
        )
        res_rep = None
        if resolve_npcs:
            res_rep = resolve_npc_race_sex_from_display_models(
                self.db,
                self.project_id,
                game_flavor=import_rep.game_flavor,
                map_version=import_rep.map_version,
            )
        return {
            "import_report": import_rep.to_dict(),
            "resolution_report": res_rep.to_dict() if res_rep is not None else None,
        }

    # ------------------------------------------------------------------
    # Text preparation & pronunciation dictionary
    # ------------------------------------------------------------------

    def import_pronunciations(self, json_path: Path | str) -> int:
        """Import pronunciation dictionary entries from JSON into SQLite."""
        pdict = PronunciationDictionary.from_json_file(json_path)
        return pdict.save_to_db(self.db, self.project_id)

    def list_pronunciations(self, *, locale: str | None = None) -> list[PronunciationEntry]:
        """List stored pronunciation dictionary entries for this project."""
        pdict = PronunciationDictionary.load_from_db(self.db, self.project_id, locale=locale)
        return list(pdict.entries)

    def prepare_text(
        self,
        *,
        policy: DynamicVarPolicy | str | None = None,
        locale: str | None = None,
        utterance_ids: Sequence[str] | None = None,
        use_llm: bool = False,
        dialect_wording: bool = False,
        text_provider: TextProvider | None = None,
        llm_base_url: str | None = None,
        auto_approve_deterministic: bool = False,
        reviewed_by: str = "system",
        max_chunk_chars: int = 280,
        skip_approved: bool = False,
    ) -> dict[str, Any]:
        """Run deterministic 6-stage text preparation (plus optional LLM revision hook).

        The wording stays as it is on screen. `dialect_wording` lets the text model suggest
        light dialect for speakers with a known culture; every such line needs a review.
        With `skip_approved`, lines whose current script is approved keep it.
        """
        eff_policy = (
            self.config.dynamic_var_policy
            if policy is None
            else (policy if isinstance(policy, DynamicVarPolicy) else DynamicVarPolicy(policy))
        )
        eff_locale = locale or self.config.locale

        prep_service = TextPreparationService(
            self.db,
            default_policy=eff_policy,
            max_chunk_chars=max_chunk_chars,
        )
        if type(use_llm) is not bool:
            raise ValueError("use_llm must be a boolean")
        if type(dialect_wording) is not bool:
            raise ValueError("dialect_wording must be a boolean")
        if dialect_wording and not use_llm:
            raise ValueError("Dialect wording needs the text model. Enable use_llm as well.")
        if skip_approved:
            utterance_ids = [
                utterance_id for utterance_id in prep_service.select_utterances(
                    self.project_id, locale=eff_locale, utterance_ids=utterance_ids
                )
                if (latest := prep_service.get_latest_revision(utterance_id)) is None
                or latest["approval_status"] != ApprovalStatus.APPROVED.value
            ]
        if use_llm:
            speech_context = self._culture_casting().text_context(dialect_wording=dialect_wording)
            if dialect_wording and speech_context is None:
                raise ValueError("Add the speech culture voices before using dialect wording.")
            target_ids = prep_service.select_utterances(
                self.project_id, locale=eff_locale, utterance_ids=utterance_ids
            )
            local = text_provider is None
            if local:
                text_provider = local_glimmer_provider(llm_base_url)
            reviser = LLMReviser(
                self.db, text_provider, policy=eff_policy, max_chunk_chars=max_chunk_chars,
                speech_context=speech_context,
            )
            pronunciations = PronunciationDictionary.load_from_db(
                self.db, self.project_id, locale=eff_locale
            )
            unavailable = None
            outcomes = []
            for uid in target_ids:
                outcome = reviser.propose_revision(
                    uid, policy=eff_policy, unavailable_code=unavailable,
                    pronunciation_dict=pronunciations,
                )
                outcomes.append(outcome)
                # A line-specific response error should not disable the entire batch.
                if local and outcome.fallback_error_code in {
                    "transport_error", "timeout", "model_unavailable", "busy", "invalid_project",
                    "unsupported_schema", "http_401", "http_403", "http_404",
                }:
                    unavailable = outcome.fallback_error_code
            return {
                "prepared_count": len(outcomes),
                "used_llm": any(o.used_llm for o in outcomes),
                "llm_applied": sum(1 for o in outcomes if o.used_llm),
                "llm_error_code": unavailable,
                "fallback_count": sum(1 for o in outcomes if o.fallback_used),
                "needs_review_count": sum(
                    1 for o in outcomes if o.approval_status == ApprovalStatus.NEEDS_REVIEW.value
                ),
                "excluded_dynamic_count": sum(
                    1
                    for o in outcomes
                    if o.deterministic_result.dynamic_var_status == "excluded_dynamic"
                ),
                "approved_count": 0,
                "revision_ids": [o.revision_id for o in outcomes],
            }

        revisions = prep_service.prepare_project(
            self.project_id,
            policy=eff_policy,
            locale=eff_locale,
            utterance_ids=utterance_ids,
        )

        approved_count = 0
        if auto_approve_deterministic:
            now = utc_now_iso()
            reviewer = reviewed_by.strip() or "system"
            with self.db.transaction():
                for rev in revisions:
                    if rev.approval_status == ApprovalStatus.DRAFT.value:
                        cur = self.db.execute(
                            """
                            UPDATE utterance_revision
                            SET approval_status = ?, reviewed_by = ?, reviewed_at = ?
                            WHERE id = ? AND id IN (
                                SELECT id FROM current_utterance_revision WHERE id = ?
                            ) AND approval_status = 'draft'
                            """,
                            (ApprovalStatus.APPROVED.value, reviewer, now,
                             rev.revision_id, rev.revision_id),
                        )
                        approved_count += cur.rowcount

        return {
            "prepared_count": len(revisions),
            "used_llm": False,
            "llm_applied": 0,
            "fallback_count": 0,
            "needs_review_count": sum(
                1 for r in revisions if r.approval_status == ApprovalStatus.NEEDS_REVIEW.value
            ),
            "excluded_dynamic_count": sum(
                1 for r in revisions if r.result.dynamic_var_status == "excluded_dynamic"
            ),
            "approved_count": approved_count,
            "revision_ids": [r.revision_id for r in revisions],
        }

    def approve_revision(
        self, revision_id: str, reviewed_by: str, *, require_latest: bool = False
    ) -> dict[str, Any]:
        """Explicitly approve a single `utterance_revision` row."""
        reviewer = reviewed_by.strip()
        if not reviewer:
            raise ValueError("reviewed_by must be non-empty")
        now = utc_now_iso()
        with self.db.transaction():
            target = self.db.fetchone(
                """
                SELECT r.spoken_text, NOT EXISTS (
                    SELECT 1 FROM current_utterance_revision newer
                    WHERE newer.utterance_id = r.utterance_id
                      AND newer.revision_number > r.revision_number
                ) AS is_latest
                FROM current_utterance_revision r
                JOIN utterance u ON u.id = r.utterance_id
                WHERE r.id = ? AND u.project_id = ?
                """,
                (revision_id, self.project_id),
            )
            if require_latest and (target is None or not target["is_latest"]):
                raise RemakerError("Script changed. Refresh and review the current revision.")
            if target is not None and not target["spoken_text"].strip():
                raise ValueError("Cannot approve an empty spoken script")
            cur = self.db.execute(
                """
                UPDATE utterance_revision
                SET approval_status = ?, reviewed_by = ?, reviewed_at = ?
                WHERE id = ? AND EXISTS (
                    SELECT 1 FROM utterance u WHERE u.project_id = ?
                      AND u.id = utterance_revision.utterance_id
                      AND u.selected_conflict_id IS utterance_revision.source_conflict_id
                )
                """,
                (ApprovalStatus.APPROVED.value, reviewer, now, revision_id, self.project_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Utterance revision not found: {revision_id!r}")
        row = self.db.fetchone("SELECT * FROM utterance_revision WHERE id = ?", (revision_id,))
        assert row is not None
        return dict(row)

    def approve_revisions(
        self,
        reviewed_by: str,
        *,
        include_needs_review: bool = False,
        utterance_ids: Sequence[str] | None = None,
        revision_ids: Sequence[str] | None = None,
    ) -> int:
        """Approve current drafts, optionally limited to explicitly reviewed revisions."""
        reviewer = reviewed_by.strip()
        if not reviewer:
            raise ValueError("reviewed_by must be non-empty")
        allowed_statuses = (
            (ApprovalStatus.DRAFT.value, ApprovalStatus.NEEDS_REVIEW.value)
            if include_needs_review
            else (ApprovalStatus.DRAFT.value,)
        )
        placeholders = ",".join("?" for _ in allowed_statuses)
        with self.db.transaction():
            rows = self.db.fetchall(
                f"""
                SELECT ur.id, ur.utterance_id, ur.spoken_text
                FROM current_utterance_revision ur
                JOIN utterance u ON u.id = ur.utterance_id
                WHERE u.project_id = ?
                  AND ur.approval_status IN ({placeholders})
                  AND ur.revision_number = (
                      SELECT MAX(ur2.revision_number)
                      FROM current_utterance_revision ur2
                      WHERE ur2.utterance_id = ur.utterance_id
                  )
                """,
                [self.project_id, *allowed_statuses],
            )
            allowed_utt_set = set(utterance_ids) if utterance_ids is not None else None
            allowed_rev_set = set(revision_ids) if revision_ids is not None else None
            now = utc_now_iso()
            approved = 0
            for row in rows:
                if not row["spoken_text"].strip():
                    continue
                if allowed_utt_set is not None and str(row["utterance_id"]) not in allowed_utt_set:
                    continue
                if allowed_rev_set is not None and str(row["id"]) not in allowed_rev_set:
                    continue
                self.db.execute(
                    """
                    UPDATE utterance_revision
                    SET approval_status = ?, reviewed_by = ?, reviewed_at = ?
                    WHERE id = ?
                    """,
                    (ApprovalStatus.APPROVED.value, reviewer, now, str(row["id"])),
                )
                approved += 1
        return approved

    def list_utterances(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
        content_type: str | None = None,
        locale: str | None = None,
    ) -> list[dict[str, Any]]:
        """List utterances with NPC metadata and latest speech revision summary."""
        clauses = ["u.project_id = ?"]
        params: list[Any] = [self.project_id]
        if content_type is not None:
            clauses.append("u.content_type = ?")
            params.append(content_type)
        if locale is not None:
            clauses.append("u.locale = ?")
            params.append(locale)
        params.extend([int(limit), int(offset)])

        rows = self.db.fetchall(
            f"""
            SELECT
                u.id, u.game_flavor, u.locale, u.content_type, u.source_identifier,
                u.npc_id, u.speaker_key, u.source_text, u.source_id, u.created_at,
                u.effective_source_text, u.effective_source_id,
                n.name AS npc_name, n.race AS npc_race, n.sex AS npc_sex,
                ur.id AS latest_revision_id,
                ur.revision_number AS latest_revision_number,
                ur.spoken_text AS latest_spoken_text,
                ur.dynamic_var_status AS dynamic_var_status,
                ur.approval_status AS revision_approval_status
            FROM effective_utterance u
            LEFT JOIN npc n ON n.id = u.npc_id AND n.project_id = u.project_id
            LEFT JOIN utterance_revision ur ON ur.id = (
                SELECT ur2.id FROM current_utterance_revision ur2
                WHERE ur2.utterance_id = u.id
                ORDER BY ur2.revision_number DESC
                LIMIT 1
            )
            WHERE {' AND '.join(clauses)}
            ORDER BY u.created_at ASC, u.id ASC
            LIMIT ? OFFSET ?
            """,
            params,
        )
        return [dict(r) for r in rows]

    def get_utterance_detail(self, utterance_id: str) -> dict[str, Any]:
        """Return immutable utterance source text, NPC, revisions, voice assignment, and jobs."""
        utt_row = self.db.fetchone(
            "SELECT * FROM effective_utterance WHERE project_id = ? AND id = ?",
            (self.project_id, utterance_id),
        )
        if utt_row is None:
            raise KeyError(f"Utterance not found: {utterance_id!r}")
        utterance = dict(utt_row)

        npc = None
        if utterance["npc_id"] is not None:
            npc_row = self.db.fetchone(
                "SELECT * FROM npc WHERE id = ? AND project_id = ?",
                (utterance["npc_id"], self.project_id),
            )
            if npc_row is not None:
                npc = dict(npc_row)

        rev_rows = self.db.fetchall(
            """
            SELECT * FROM utterance_revision
            WHERE utterance_id = ?
            ORDER BY revision_number ASC
            """,
            (utterance_id,),
        )
        revisions = [
            {**dict(r), "is_current_source":
                r["source_conflict_id"] == utterance["selected_conflict_id"]}
            for r in rev_rows
        ]

        resolution = None
        try:
            resolution = AssignmentResolver(self.db).resolve_utterance(
                self.project_id, utterance_id
            ).to_dict()
        except Exception:
            resolution = None

        job_rows = self.db.fetchall(
            """
            SELECT rj.*,
                   a.qc_status AS delivery_qc_status,
                   a.approval_status AS delivery_approval_status
            FROM render_job rj
            JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
            LEFT JOIN artifact a ON a.id = rj.delivery_artifact_id
            WHERE rj.project_id = ? AND ur.utterance_id = ?
            ORDER BY rj.created_at DESC
            """,
            (self.project_id, utterance_id),
        )

        return {
            "utterance": utterance,
            "npc": npc,
            "revisions": revisions,
            "voice_resolution": resolution,
            "render_jobs": [dict(r) for r in job_rows],
        }

    def update_revision_text(
        self,
        utterance_id: str,
        spoken_text: str,
        reviewed_by: str,
        *,
        delivery_plan: DeliveryPlan | None = None,
        approve: bool = True,
        expected_revision_id: str | None = None,
        expected_source_id: str | None = None,
    ) -> dict[str, Any]:
        """Append an edit. Editors can pin a source and its revision (None if unprepared)."""
        clean_text = spoken_text.strip()
        if not clean_text:
            raise ValueError("spoken_text must be non-empty")
        reviewer = reviewed_by.strip()
        if not reviewer:
            raise ValueError("reviewed_by must be non-empty")

        now = utc_now_iso()
        rev_id = f"rev-{uuid.uuid4().hex[:16]}"
        spoken_sha = sha256_text(clean_text)
        approval_status = ApprovalStatus.APPROVED.value if approve else ApprovalStatus.DRAFT.value

        with self.db.transaction():
            utt_row = self.db.fetchone(
                """
                SELECT selected_conflict_id, effective_source_id FROM effective_utterance
                WHERE project_id = ? AND id = ?
                """,
                (self.project_id, utterance_id),
            )
            if utt_row is None:
                raise KeyError(f"Utterance not found: {utterance_id!r}")
            latest = self.db.fetchone(
                """
                SELECT id, spoken_text, ruleset_version, dynamic_var_status, delivery_plan_json
                FROM current_utterance_revision
                WHERE utterance_id = ?
                ORDER BY revision_number DESC
                LIMIT 1
                """,
                (utterance_id,),
            )
            if expected_source_id is not None or expected_revision_id is not None:
                if (
                    expected_source_id is not None
                    and expected_source_id != utt_row["effective_source_id"]
                ) or expected_revision_id != (latest["id"] if latest else None):
                    raise RemakerError("Script changed. Refresh and review the current revision.")
            next_num = self.db.next_revision_number(utterance_id, utt_row["selected_conflict_id"])
            prev_text = str(latest["spoken_text"]) if latest is not None else ""
            ruleset = str(latest["ruleset_version"]) if latest is not None else "manual-edit"
            if delivery_plan is None and latest is not None:
                plan_json = latest["delivery_plan_json"]
            else:
                plan_json = canonical_json((delivery_plan or DeliveryPlan()).to_dict())
            dyn_status = str(latest["dynamic_var_status"]) if latest else "none"
            if dyn_status != "excluded_dynamic":
                # The editor supplies the final spoken words. No substitutions
                # run after this step, so any remaining placeholder needs review.
                if analyze_tokens(clean_text).has_dynamic_vars:
                    dyn_status = "unsupported_dynamic"
                    if not approve:
                        approval_status = ApprovalStatus.NEEDS_REVIEW.value
                elif dyn_status != "none":
                    dyn_status = "resolved_neutral"

            tlog = [
                {
                    "stage": "manual",
                    "rule_id": "human_revision_edit",
                    "before": prev_text,
                    "after": clean_text,
                    "reviewed_by": reviewer,
                }
            ]
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, llm_model_id, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, confidence, evidence_json, approval_status,
                    reviewed_by, reviewed_at, created_at, source_conflict_id
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id,
                    utterance_id,
                    next_num,
                    clean_text,
                    spoken_sha,
                    ruleset,
                    plan_json,
                    canonical_json(tlog),
                    dyn_status,
                    approval_status,
                    reviewer,
                    now if approve else None,
                    now,
                    utt_row["selected_conflict_id"],
                ),
            )

        created = self.db.fetchone("SELECT * FROM utterance_revision WHERE id = ?", (rev_id,))
        assert created is not None
        return dict(created)

    # ------------------------------------------------------------------
    # Voices & assignments
    # ------------------------------------------------------------------

    def _tts_identity(
        self, provider_id: str | None, revision: str | None,
    ) -> tuple[str, str]:
        """Resolve the same engine and model identity as the worker handshake."""
        name = self.config.default_tts_provider if provider_id is None else provider_id
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("A TTS provider ID is required")
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise ConfigError("Expected a non-empty model revision")
        name = name.strip()
        spec = worker_spec(name)
        if spec is not None:
            name = spec.recipe_id
        if name == "synthetic-tts-local":
            return name, revision or "synthetic-v1"
        if name not in self.recipe_registry:
            if revision is None:
                raise ConfigError("A custom TTS provider requires an explicit model revision")
            return name, revision.strip()
        recipe = self.get_recipe(name)
        if recipe.task != ModelTask.TTS:
            raise ConfigError(f"{name} is not a TTS recipe")
        return name, revision.strip() if revision else recipe.model_identifier

    def seed_archetypes(
        self,
        *,
        catalog_path: Path | str | None = None,
        provider_id: str | None = None,
        model_revision: str | None = None,
        auto_approve: bool = False,
        reviewed_by: str = "system",
    ) -> list[dict[str, Any]]:
        """Seed original fantasy voice archetypes and fallback assignments into SQLite."""
        provider_id, model_revision = self._tts_identity(provider_id, model_revision)
        resolved_catalog = catalog_path
        if resolved_catalog is None and self._recipes_dir is not None:
            resolved_catalog = self._recipes_dir / "archetypes.json"
        registry = VoiceRegistry(self.db)
        return registry.seed_archetype_profiles(
            self.project_id,
            catalog_path=resolved_catalog,
            provider_id=provider_id,
            model_revision=model_revision,
            auto_approve=auto_approve,
            reviewed_by=reviewed_by,
        )

    def _culture_casting(self) -> CultureCasting:
        own = self._recipes_dir / CATALOG_FILE if self._recipes_dir is not None else None
        return CultureCasting(
            self.db, self.project_id,
            shipped_catalog=own if own is not None and own.is_file() else None,
        )

    def seed_cultures(
        self,
        *,
        catalog_path: Path | str | None = None,
        use_shipped: bool = False,
        cultures: Sequence[str] | None = None,
        used_only: bool = False,
        provider_id: str | None = None,
        model_revision: str | None = None,
        reviewed_by: str = "system",
        preview: bool = False,
    ) -> dict[str, Any]:
        """Add or update voices per speech culture, always as drafts. A preview changes nothing."""
        provider_id, model_revision = self._tts_identity(provider_id, model_revision)
        return self._culture_casting().seed(
            catalog_path=catalog_path, use_shipped=use_shipped, cultures=cultures,
            used_only=used_only, provider_id=provider_id, model_revision=model_revision,
            reviewed_by=reviewed_by, preview=preview,
        )

    def set_culture_speech(
        self, culture_id: str, *, accent: str | None = None, rhythm: str | None = None,
        source: str | None = None, preview: bool = False,
    ) -> dict[str, Any]:
        """Change the accent, rhythm or accent source shared by all voices of a culture."""
        return self._culture_casting().set_way_of_speaking(
            culture_id, accent=accent, rhythm=rhythm, source=source, preview=preview
        )

    def review_voice_accent(
        self, slug: str, status: str, *, checked_by: str, matches: bool | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record an accent check. Only a person who listened may confirm an accent."""
        return self._culture_casting().review_accent(
            slug, status, checked_by=checked_by, matches=matches, note=note
        )

    def culture_overview(self) -> dict[str, Any]:
        """List speech cultures with their speakers, lines and voices."""
        return self._culture_casting().overview(
            engine_id=self._tts_identity(None, None)[0],
            game_flavor=self.config.game_flavor.value, locale=self.config.locale,
        )

    def explain_culture(self, speaker_key: str) -> dict[str, Any]:
        """Explain which speech culture one speaker has and why."""
        return self._culture_casting().explain(
            speaker_key, engine_id=self._tts_identity(None, None)[0], locale=self.config.locale
        )

    def list_voice_profiles(
        self,
        *,
        status: ProfileStatus | str | None = None,
        archetype_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List voice profiles in this project."""
        return VoiceRegistry(self.db).list_profiles(
            self.project_id,
            status=status,
            archetype_id=archetype_id,
        )

    def create_voice_profile(
        self,
        *,
        slug: str,
        display_name: str,
        description: str = "",
        creation_method: CreationMethod | str = CreationMethod.VOICE_DESIGN,
        rights_status: str = "unverified",
        consent_notes: str = "",
        provider_id: str | None = None,
        model_revision: str | None = None,
        archetype_id: str | None = None,
        reference_audio_sha256: str | None = None,
        reference_transcript: str | None = None,
        design_instruction: str | None = None,
        reusable_prompt_sha256: str | None = None,
        supported_languages: Sequence[str] = ("enUS",),
        status: ProfileStatus | str = ProfileStatus.DRAFT,
        reviewed_by: str | None = None,
    ) -> dict[str, Any]:
        """Create a versioned voice profile with full provenance tracking."""
        provider_id, model_revision = self._tts_identity(provider_id, model_revision)
        return VoiceRegistry(self.db).create_profile(
            self.project_id,
            slug=slug,
            display_name=display_name,
            description=description,
            creation_method=creation_method,
            rights_status=rights_status,
            consent_notes=consent_notes,
            provider_id=provider_id,
            model_revision=model_revision,
            archetype_id=archetype_id,
            reference_audio_sha256=reference_audio_sha256,
            reference_transcript=reference_transcript,
            design_instruction=design_instruction,
            reusable_prompt_sha256=reusable_prompt_sha256,
            supported_languages=supported_languages,
            status=status,
            reviewed_by=reviewed_by,
        )

    def attach_voice_recording(
        self, slug: str, audio_path: Path | str, transcript: str, *,
        generated_with: str = "", consent: str = "",
    ) -> dict[str, Any]:
        """Create a draft version of a voice that clones a generated or consented recording."""
        return attach_recording(
            self.db, self._artifact_store, self.project_id, slug, audio_path, transcript,
            generated_with=generated_with, consent=consent,
        )

    def _require_project_voice(self, profile_id: str) -> None:
        if self.db.fetchone(
            "SELECT id FROM voice_profile WHERE id = ? AND project_id = ?",
            (profile_id, self.project_id),
        ) is None:
            raise KeyError(f"Voice profile not found in current project: {profile_id!r}")

    def approve_voice_profile(self, profile_id: str, reviewed_by: str) -> dict[str, Any]:
        """Enforce provenance/consent checks and approve a voice profile."""
        with self.db.transaction():
            self._require_project_voice(profile_id)
            return VoiceRegistry(self.db).approve_profile(profile_id, reviewed_by)

    def bump_voice_profile(
        self,
        profile_id: str,
        *,
        retire_previous: bool = True,
        invalidate_jobs: bool = True,
        **updates: Any,
    ) -> dict[str, Any]:
        """Bump a voice profile version and optionally selectively invalidate stale render jobs."""
        with self.db.transaction():
            self._require_project_voice(profile_id)
            bumped = VoiceRegistry(self.db).bump_profile(
                profile_id,
                retire_previous=retire_previous,
                **updates,
            )
            if invalidate_jobs and retire_previous:
                inv = InvalidationPlanner(self.db).invalidate_for_profile_change(
                    self.project_id,
                    old_profile_id=profile_id,
                    new_profile_id=str(bumped["id"]),
                )
                bumped = dict(bumped)
                bumped["invalidation"] = inv.to_dict()
            return bumped

    def add_voice_assignment(
        self,
        scope_type: AssignmentScope | str,
        scope_key: str,
        voice_profile_id: str,
        *,
        priority: int = 100,
        reason: str = "",
        assigned_by: str = "system",
    ) -> str:
        """Create an active voice assignment rule at one of the precedence scopes."""
        with self.db.transaction():
            rule_id = AssignmentResolver(self.db).add_assignment(
                self.project_id,
                scope_type,
                scope_key,
                voice_profile_id,
                priority=priority,
                reason=reason,
                assigned_by=assigned_by,
            )
            if self.db.fetchone(
                "SELECT 1 FROM render_job WHERE project_id = ? AND state != 'cancelled' LIMIT 1",
                (self.project_id,),
            ):
                InvalidationPlanner(self.db).invalidate_for_assignment_change(self.project_id)
            return rule_id

    def assign_voices(self) -> list[AssignmentResolution]:
        """Resolve all NPCs in this project across the deterministic precedence tiers."""
        return AssignmentResolver(self.db).resolve_all_npcs(self.project_id)

    def explain_voice_assignment(
        self, speaker_key: str, *, locale: str | None = None
    ) -> AssignmentResolution:
        """Explain a speaker's voice using metadata in the chosen project language."""
        clean_key = speaker_key.strip().lower()
        parts = clean_key.split(":")
        resolver = AssignmentResolver(self.db)
        if len(parts) == 3 and parts[2].isdigit():
            row = self.db.fetchone(
                """
                SELECT id FROM npc
                WHERE project_id = ?
                  AND LOWER(game_flavor) = ?
                  AND LOWER(entity_type) = ?
                  AND entity_id = ?
                  AND locale = ?
                LIMIT 1
                """,
                (self.project_id, parts[0], parts[1], int(parts[2]), locale or self.config.locale),
            )
            if row is not None:
                return resolver.resolve_npc(self.project_id, str(row["id"]))
        return resolver.resolve_speaker_key_only(self.project_id, clean_key)

    def design_voice_audition(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str | None = None,
        seed: int = 42,
        tts_provider: TTSProvider | None = None,
        archetype_hints: dict[str, str] | None = None,
    ) -> DesignVoiceResult:
        """Audition an original voice description via a TTSProvider and store WAV in references."""
        req_id = f"aud-{uuid.uuid4().hex[:12]}"
        out_path = self._paths.references_dir / f"{req_id}.wav"
        req = DesignVoiceRequest(
            request_id=req_id,
            description=description,
            audition_text=audition_text,
            locale=locale or self.config.locale,
            output_wav_path=out_path,
            seed=seed,
            archetype_hints=dict(archetype_hints or {}),
        )
        if tts_provider is not None:
            return tts_provider.design_voice(req)
        engine = self.config.default_tts_provider
        if engine == "synthetic-tts-local":
            return SyntheticTTSProvider().design_voice(req)
        with local_tts_session(self.recipe_registry, engine, needs_voice_design=True) as provider:
            return provider.design_voice(req)

    # ------------------------------------------------------------------
    # Render queue & synthesis
    # ------------------------------------------------------------------

    def build_render_queue(
        self,
        *,
        provider_id: str | None = None,
        model_revision: str | None = None,
        mastering_preset_id: str | None = None,
        generation_params: Mapping[str, Any] | None = None,
        max_attempts: int = 3,
        only_approved_revisions: bool = False,
        game_flavor: GameFlavor | str | None = None,
        skip_progress: bool = False,
    ) -> QueueBuildReport:
        """Enqueue pending render jobs with canonical content-addressed cache deduplication."""
        provider_id, model_revision = self._tts_identity(provider_id, model_revision)
        preset = get_preset(mastering_preset_id or self.config.default_mastering_preset)
        mgr = RenderQueueManager(self.db, self._artifact_store)
        return mgr.build_queue(
            self.project_id,
            provider_id=provider_id,
            model_revision=model_revision,
            mastering_preset_id=preset.preset_id,
            mastering_preset_hash=preset.preset_hash,
            generation_params=generation_params,
            max_attempts=max_attempts,
            only_approved_revisions=only_approved_revisions,
            game_flavor=GameFlavor(game_flavor).value if game_flavor is not None else None,
            skip_progress=skip_progress,
        )

    def run_render_queue(
        self,
        *,
        tts_provider: TTSProvider | None = None,
        batch_size: int = 16,
        max_jobs: int | None = None,
        lease_owner: str = "studio-worker",
        lease_ttl_seconds: int = 300,
        should_pause: Callable[[], bool] | None = None,
        reclaim_stale: bool = True,
    ) -> QueueRunReport:
        """Use the selected project worker unless a provider is supplied explicitly."""
        if tts_provider is None and self.config.default_tts_provider != "synthetic-tts-local":
            return self.run_render_queue_subprocess(
                batch_size=batch_size, max_jobs=max_jobs, lease_owner=lease_owner,
                lease_ttl_seconds=lease_ttl_seconds, should_pause=should_pause,
                reclaim_stale=reclaim_stale,
            )
        provider = tts_provider or SyntheticTTSProvider()
        mgr = RenderQueueManager(self.db, self._artifact_store)
        return mgr.run_batch(
            self.project_id,
            provider,
            batch_size=batch_size,
            max_jobs=max_jobs,
            lease_owner=lease_owner,
            lease_ttl_seconds=lease_ttl_seconds,
            should_pause=should_pause,
            reclaim_stale=reclaim_stale,
        )

    def run_render_queue_subprocess(
        self,
        *,
        sample_rate_hz: int = 44100,
        engine_id: str | None = None,
        model_revision: str | None = None,
        batch_size: int = 16,
        max_workers: int | None = None,
        max_jobs: int | None = None,
        lease_owner: str = "subprocess-worker",
        lease_ttl_seconds: int = 300,
        should_pause: Callable[[], bool] | None = None,
        reclaim_stale: bool = True,
        worker_command: Sequence[str] | None = None,
        default_timeout_s: float | None = None,
        models_root: Path | None = None,
    ) -> QueueRunReport:
        """Run the selected local model, a supplied worker, or parallel synthetic workers."""
        if worker_command is None and engine_id is None:
            engine_id = self.config.default_tts_provider
        if worker_command is None and engine_id != "synthetic-tts-local":
            engine, revision = self._tts_identity(engine_id, model_revision)
            if worker_spec(engine) and revision != self.get_recipe(engine).model_identifier:
                raise ConfigError("The installed model does not match the requested revision")
            if max_workers is not None and (type(max_workers) is not int or max_workers != 1):
                raise ValueError("A local model runs in one worker. Use max_workers=1.")
            if batch_size < 1 or (max_jobs is not None and max_jobs < 0):
                raise ValueError("Invalid batch size or job limit")
            if max_jobs == 0:
                return QueueRunReport(0, 0, 0, 0, 0, False, 0)
            manager = RenderQueueManager(self.db, self._artifact_store)
            reclaimed = len(manager.reclaim_stale_jobs(self.project_id)) if reclaim_stale else 0
            if not manager.has_matching_work(self.project_id, (engine, revision)):
                return QueueRunReport(0, 0, 0, 0, 0, False, reclaimed)
            if should_pause is not None and should_pause():
                return QueueRunReport(0, 0, 0, 0, 0, True, reclaimed)
            needs_design = engine == "qwen3-tts-1.7b-base" and bool(self.db.fetchone(
                f"""SELECT 1 FROM render_job j
                    JOIN voice_profile vp ON vp.id=j.voice_profile_id
                    JOIN current_utterance_revision ur ON ur.id=j.utterance_revision_id
                    {SELECTED_ANCHOR_JOIN}
                    WHERE j.project_id=? AND j.provider_id=? AND j.model_revision=?
                      AND j.state='pending' AND vp.reference_audio_sha256 IS NULL
                      AND vp.reusable_prompt_sha256 IS NULL
                      AND va.reference_audio_sha256 IS NULL LIMIT 1""",
                (self.project_id, engine, revision),
            ))
            with local_tts_session(
                self.recipe_registry, engine, models_root=models_root,
                timeout_s=default_timeout_s if default_timeout_s is not None else 180.0,
                needs_voice_design=needs_design,
            ) as provider:
                report = self.run_render_queue(
                    tts_provider=provider, batch_size=batch_size, max_jobs=max_jobs,
                    lease_owner=lease_owner, lease_ttl_seconds=lease_ttl_seconds,
                    should_pause=should_pause, reclaim_stale=False,
                )
                return replace(report, reclaimed_stale=reclaimed)

        if default_timeout_s is None:
            default_timeout_s = 30.0
        if worker_command is not None:
            if max_workers is not None and (type(max_workers) is not int or max_workers != 1):
                raise ValueError("A custom worker command requires max_workers=1")
            providers = [
                SubprocessTTSProvider(
                    WorkerSupervisor(worker_command, default_timeout_s=default_timeout_s)
                )
            ]
        else:
            if model_revision is None:
                model_revision = "synthetic-v1"
            if engine_id not in (None, "synthetic-tts-local") or model_revision != "synthetic-v1":
                raise ValueError("The built-in subprocess can only run the synthetic provider")
            workers = min(cpu_worker_count(max_workers), max(1, batch_size))
            if max_jobs is not None:
                workers = min(workers, max(1, max_jobs))
            providers = [
                SubprocessTTSProvider.for_synthetic_worker(
                    sample_rate_hz=sample_rate_hz,
                    engine_id="synthetic-tts-local",
                    model_revision=model_revision,
                    default_timeout_s=default_timeout_s,
                )
                for _ in range(workers)
            ]

        with ExitStack() as stack:
            # Providers start on first synthesis. Empty, paused and cached jobs cost no process.
            for provider in providers:
                stack.callback(provider.close)
            mgr = RenderQueueManager(self.db, self._artifact_store)
            return mgr.run_batch(
                self.project_id,
                providers[0],
                additional_providers=providers[1:],
                batch_size=batch_size,
                max_jobs=max_jobs,
                lease_owner=lease_owner,
                lease_ttl_seconds=lease_ttl_seconds,
                should_pause=should_pause,
                reclaim_stale=reclaim_stale,
            )

    def queue_status(self) -> QueueStatusSummary:
        """Return render job counts grouped by canonical `JobState`."""
        return RenderQueueManager(self.db, self._artifact_store).status(self.project_id)

    def list_render_jobs(self, *, state: JobState | str | None = None) -> list[dict[str, Any]]:
        """List render jobs for this project optionally filtered by state."""
        return RenderQueueManager(self.db, self._artifact_store).list_jobs(
            self.project_id, state=state
        )

    def retry_failed_jobs(self) -> int:
        """Reset all failed render jobs back to pending with fresh retry budgets."""
        return RenderQueueManager(self.db, self._artifact_store).retry_failed(self.project_id)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending, running, or failed render job."""
        return RenderQueueManager(self.db, self._artifact_store).cancel_job(
            job_id, project_id=self.project_id
        )

    def reclaim_stale_jobs(
        self,
        *,
        now_iso: str | None = None,
        force_all_running: bool = False,
    ) -> list[str]:
        """Reclaim expired (or all, on crash recovery) `running` render jobs."""
        return RenderQueueManager(self.db, self._artifact_store).reclaim_stale_jobs(
            self.project_id,
            now_iso=now_iso,
            force_all_running=force_all_running,
        )

    # ------------------------------------------------------------------
    # Audio mastering & automated QC
    # ------------------------------------------------------------------

    def _job_paces(self, jobs: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
        """Return the pace of each job's voice from the project's cultures or the archetypes."""
        catalog = self._culture_casting().catalog()
        own = self._recipes_dir / "archetypes.json" if self._recipes_dir is not None else None
        archetypes = {
            item.id: item.pace
            for item in load_archetypes_catalog(own if own and own.is_file() else None)
        }
        paces: dict[str, str] = {}
        for job_id, job in jobs.items():
            for name in (str(job["slug"]), str(job["archetype_id"] or "")):
                culture = catalog.culture_of_voice(name)
                pace = culture.pace if culture is not None else archetypes.get(name)
                if pace is not None:
                    paces[job_id] = pace
                    break
        return paces

    def master_succeeded_jobs(
        self,
        preset_id: str | None = None,
        *,
        job_ids: Sequence[str] | None = None,
        force_remaster: bool = False,
        keep_pace: bool = False,
        max_workers: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> dict[str, Any]:
        """Master succeeded render jobs via real FFmpeg and persist delivery artifacts.

        Clips that speak faster than the pace of their voice are slowed down, unless
        `keep_pace` is set. The masters stay as the engine made them.
        """
        workers = cpu_worker_count(max_workers)
        resolved_tools = tools or FFmpegTools.resolve()
        override_preset: MasteringPreset | None = (
            get_preset(preset_id) if preset_id is not None else None
        )

        states = (
            (JobState.SUCCEEDED.value, JobState.APPROVED.value)
            if force_remaster
            else (JobState.SUCCEEDED.value,)
        )
        placeholders = ",".join("?" for _ in states)
        delivery_filter = "" if force_remaster else "AND rj.delivery_artifact_id IS NULL"

        rows = self.db.fetchall(
            f"""
            SELECT
                rj.id AS job_id,
                rj.mastering_preset_id AS mastering_preset_id,
                rj.master_artifact_id AS master_artifact_id,
                rj.delivery_artifact_id, rj.state, rj.cache_key,
                rj.provider_id, rj.model_revision, rj.generation_params_json,
                ur.spoken_text, ur.spoken_text_sha256, ur.delivery_plan_json,
                vp.profile_revision_hash, vp.slug, vp.archetype_id,
                u.game_flavor, u.locale,
                a.rel_path AS master_rel_path,
                a.sha256 AS master_sha256
            FROM render_job rj
            JOIN artifact a ON a.id = rj.master_artifact_id AND a.project_id = rj.project_id
            JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
            JOIN utterance u ON u.id = ur.utterance_id AND u.project_id = rj.project_id
            JOIN voice_profile vp ON vp.id = rj.voice_profile_id AND vp.project_id = rj.project_id
            WHERE rj.project_id = ? AND a.kind = 'masters'
              AND rj.state IN ({placeholders})
              AND rj.master_artifact_id IS NOT NULL
              {delivery_filter}
            ORDER BY rj.created_at ASC, rj.id ASC
            """,
            [self.project_id, *states],
        )

        allowed_jobs = set(job_ids) if job_ids is not None else None
        snapshots = {str(r["job_id"]): r for r in rows}
        work_items: list[tuple[str, Path, MasteringPreset]] = []
        for row in rows:
            jid = str(row["job_id"])
            if allowed_jobs is not None and jid not in allowed_jobs:
                continue
            master_path = self._artifact_store.resolve_path(str(row["master_rel_path"]))
            preset = override_preset or get_preset(
                str(row["mastering_preset_id"] or self.config.default_mastering_preset)
            )
            work_items.append((jid, master_path, preset))

        if not work_items:
            return {
                "mastered_count": 0,
                "slowed_count": 0,
                "failed_count": 0,
                "delivery_artifact_ids": [],
                "errors": [],
            }

        paces = {} if keep_pace else self._job_paces(snapshots)
        mastered_results: list[tuple[str, MasteringResult, Path]] = []
        errors: list[dict[str, str]] = []

        with tempfile.TemporaryDirectory(prefix="wvr_studio_master_") as raw_tmp:
            tmp_dir = Path(raw_tmp)

            def _run_one(
                item: tuple[str, Path, MasteringPreset],
            ) -> tuple[str, MasteringResult, Path]:
                jid, master_path, preset = item
                if sha256_file(master_path) != snapshots[jid]["master_sha256"]:
                    raise RemakerError("Master SHA-256 differs from the recorded artifact")
                out_file = tmp_dir / f"{uuid.uuid4().hex}.{preset.format}"
                pipeline = AudioMasteringPipeline(artifact_store=None, tools=resolved_tools)
                tempo = tempo_for_pace(
                    master_path, str(snapshots[jid]["spoken_text"]), paces.get(jid)
                )
                res = pipeline.master_audio(
                    master_path, out_file, preset, archive=False, tempo=tempo
                )
                return jid, res, out_file

            if workers == 1 or len(work_items) == 1:
                for item in work_items:
                    try:
                        mastered_results.append(_run_one(item))
                    except Exception as exc:
                        errors.append({"job_id": item[0], "error": str(exc)})
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [(item[0], pool.submit(_run_one, item)) for item in work_items]
                    for jid, fut in futures:
                        try:
                            mastered_results.append(fut.result())
                        except Exception as exc:
                            errors.append({"job_id": jid, "error": str(exc)})

            # Persist all delivery artifacts and render_job links on the main SQLite thread
            delivery_artifact_ids: list[str] = []
            slowed_count = 0
            now = utc_now_iso()
            with self.db.transaction():
                for jid, res, out_file in mastered_results:
                    snapshot = snapshots[jid]
                    current = self.db.fetchone(
                        """
                        SELECT id FROM render_job
                        WHERE id = ? AND project_id = ? AND state = ?
                          AND master_artifact_id = ? AND delivery_artifact_id IS ?
                        """,
                        (jid, self.project_id, snapshot["state"], snapshot["master_artifact_id"],
                         snapshot["delivery_artifact_id"]),
                    )
                    if current is None:
                        errors.append({"job_id": jid, "error": "Job changed while mastering"})
                        continue
                    cache_key = snapshot["cache_key"]
                    if override_preset and snapshot["mastering_preset_id"] != res.preset_id:
                        cache_key = revision_cache_key(
                            game_flavor=snapshot["game_flavor"], locale=snapshot["locale"],
                            spoken_text_sha256=snapshot["spoken_text_sha256"],
                            delivery=DeliveryPlan.from_dict(
                                strict_json_object(snapshot["delivery_plan_json"])
                            ),
                            profile_hash=snapshot["profile_revision_hash"],
                            provider_id=snapshot["provider_id"],
                            model_revision=snapshot["model_revision"],
                            generation_params=normalize_generation_params(
                                strict_json_object(snapshot["generation_params_json"])
                            ),
                            preset_hash=override_preset.preset_hash,
                        )
                    stored = self._artifact_store.store_file("delivery", out_file, ext=res.format)
                    art_id = f"art-{uuid.uuid4().hex[:16]}"
                    self.db.execute(
                        """
                        INSERT INTO artifact (
                            id, project_id, kind, rel_path, sha256, byte_size, format,
                            sample_rate_hz, channels, duration_ms,
                            qc_status, qc_summary_json, approval_status, created_at
                        ) VALUES (?, ?, 'delivery', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            art_id,
                            self.project_id,
                            stored.rel_path,
                            stored.sha256,
                            stored.byte_size,
                            res.format,
                            res.sample_rate_hz,
                            res.channels,
                            res.duration_ms,
                            QCStatus.PENDING.value,
                            canonical_json({"pace": paces[jid], "tempo": res.tempo})
                            if res.tempo < 1.0 else None,
                            ApprovalStatus.DRAFT.value,
                            now,
                        ),
                    )
                    self.db.execute(
                        """
                        UPDATE render_job
                        SET delivery_artifact_id = ?,
                            mastering_preset_id = ?,
                            cache_key = ?,
                            state = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (art_id, res.preset_id, cache_key, JobState.SUCCEEDED.value, now, jid),
                    )
                    delivery_artifact_ids.append(art_id)
                    slowed_count += res.tempo < 1.0

        return {
            "mastered_count": len(delivery_artifact_ids),
            "slowed_count": slowed_count,
            "failed_count": len(errors),
            "delivery_artifact_ids": delivery_artifact_ids,
            "errors": errors,
        }

    def run_qc(
        self,
        *,
        asr_provider: ASRProvider | None = None,
        use_local_asr: bool = False,
        models_root: Path | None = None,
        watchlist: Sequence[str] = (),
        artifact_ids: Sequence[str] | None = None,
        include_already_checked: bool = False,
        max_workers: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> dict[str, Any]:
        """Run automated Signal QC (and optional ASR/Text QC) on delivery artifacts."""
        if type(use_local_asr) is not bool:
            raise ValueError("use_local_asr must be a boolean")
        if use_local_asr and asr_provider is not None:
            raise ValueError("Select exactly one ASR provider")
        want_asr = use_local_asr or asr_provider is not None
        workers = cpu_worker_count(max_workers)
        resolved_tools = tools or FFmpegTools.resolve()
        status_filter = "" if include_already_checked else "AND a.qc_status = 'pending'"
        if not include_already_checked and want_asr:
            summary = "(CASE WHEN json_valid(a.qc_summary_json) THEN a.qc_summary_json END)"
            if recognition_mode(asr_provider) == "simulated":
                # Legacy records already have a WER even though they lack a mode.
                missing = f"json_extract({summary}, '$.wer') IS NULL"
            else:
                missing = f"json_extract({summary}, '$.asr_mode') IS NOT 'transcription'"
            status_filter = f"AND (a.qc_status = 'pending' OR {missing})"

        rows = self.db.fetchall(
            f"""
            SELECT
                a.id AS artifact_id,
                a.rel_path AS rel_path, a.sha256,
                ur.spoken_text AS spoken_text,
                u.locale AS locale
            FROM artifact a
            JOIN render_job rj ON rj.delivery_artifact_id = a.id AND rj.project_id = a.project_id
            JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
            JOIN utterance u ON u.id = ur.utterance_id
            WHERE a.project_id = ?
              AND a.kind = 'delivery'
              {status_filter}
            ORDER BY a.created_at ASC, a.id ASC
            """,
            (self.project_id,),
        )

        allowed = set(artifact_ids) if artifact_ids is not None else None
        targets: list[tuple[str, Path, str, str, str]] = []
        seen_art: set[str] = set()
        for row in rows:
            aid = str(row["artifact_id"])
            if aid in seen_art:
                continue
            if allowed is not None and aid not in allowed:
                continue
            seen_art.add(aid)
            audio_path = self._artifact_store.resolve_path(str(row["rel_path"]))
            targets.append((
                aid, audio_path, str(row["spoken_text"]), str(row["locale"]), str(row["sha256"])
            ))

        if not targets:
            return {
                "evaluated": 0,
                "passed": 0,
                "warning": 0,
                "failed": 0,
                "reports": [],
            }

        signal_analyzer = SignalQCAnalyzer(tools=resolved_tools)
        pipeline = QCPipeline(self.db, signal_analyzer)
        locale_watchlists = {
            loc: pipeline.project_watchlist(self.project_id, loc)
            for loc in {item[3] for item in targets}
            if want_asr
        }

        def analyze_signal(item: tuple[str, Path, str, str, str]) -> SignalQCReport:
            _, audio_path, spoken_text, _, digest = item
            return signal_analyzer.analyze(
                audio_path, spoken_text=spoken_text, is_mastered=True, expected_sha256=digest
            )

        # Feed one recognizer from the parallel FFmpeg jobs. A failed
        # transcription aborts the batch before another model load or any DB writes.
        analyzed: list[tuple[str, SignalQCReport, TextQCReport | None]] = []
        text_analyzer = None
        with ExitStack() as stack:
            if workers > 1 and len(targets) > 1:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                signals = pool.map(analyze_signal, targets)
            else:
                signals = map(analyze_signal, targets)
            for item, sig_rep in zip(targets, signals, strict=True):
                aid, audio_path, spoken_text, loc, _ = item
                txt_rep = None
                if want_asr and not (
                    {QC_DECODE_FAILED, QC_HASH_MISMATCH} & set(sig_rep.failed_codes)
                ):
                    if text_analyzer is None:
                        if use_local_asr:
                            asr_provider = stack.enter_context(
                                local_asr_session(self.recipe_registry, models_root=models_root)
                            )
                        text_analyzer = TextQCAnalyzer(asr_provider, watchlist=watchlist)
                    txt_rep = text_analyzer.analyze(
                        audio_path, spoken_text, locale=loc, pronunciations=locale_watchlists[loc]
                    )
                analyzed.append((aid, sig_rep, txt_rep))

        # Persist QC results atomically on the main SQLite thread
        reports_out: list[dict[str, Any]] = []
        with self.db.transaction():
            for aid, sig_rep, txt_rep in analyzed:
                report = pipeline.persist_analysis(aid, sig_rep, txt_rep)
                reports_out.append({
                    "artifact_id": aid,
                    "qc_status": report.qc_status.value,
                    "passed": report.passed,
                    "failed_codes": list(report.failed_codes),
                    "warning_codes": list(report.warning_codes),
                    "checked_at": report.checked_at,
                })

        return {
            "evaluated": len(reports_out),
            "passed": sum(r["qc_status"] == QCStatus.PASSED.value for r in reports_out),
            "warning": sum(r["qc_status"] == QCStatus.WARNING.value for r in reports_out),
            "failed": sum(r["qc_status"] == QCStatus.FAILED.value for r in reports_out),
            "reports": reports_out,
        }

    def acoustic_report(
        self, *, voice_profile_id: str | None = None, max_workers: int | None = None
    ) -> dict[str, Any]:
        """Estimate noise, decay and voice consistency of masters without changing any state."""
        return build_acoustic_report(
            self.db, self.project_id, self._artifact_store.resolve_path,
            voice_profile_id=voice_profile_id, workers=cpu_worker_count(max_workers),
        )

    def _require_delivery(self, artifact_id: str, *, verify: bool = False) -> None:
        row = self.db.fetchone(
            "SELECT rel_path, sha256 FROM artifact "
            "WHERE project_id = ? AND id = ? AND kind = 'delivery'",
            (self.project_id, artifact_id),
        )
        if row is None:
            raise RemakerError(f"Delivery artifact not found in this project: {artifact_id!r}")
        if verify and not self._artifact_store.verify(row["rel_path"], row["sha256"]):
            raise RemakerError(f"Delivery is missing or its SHA-256 changed: {artifact_id!r}")

    def list_qc_results(
        self,
        *,
        artifact_id: str | None = None,
        qc_status: QCStatus | str | None = None,
    ) -> list[dict[str, Any]]:
        """List delivery artifacts and their persisted QC results."""
        if artifact_id is not None:
            self._require_delivery(artifact_id)
            return QCPipeline(self.db).get_qc_results(artifact_id)

        clauses = ["a.project_id = ?", "a.kind = 'delivery'"]
        params: list[Any] = [self.project_id]
        if qc_status is not None:
            st = qc_status if isinstance(qc_status, QCStatus) else QCStatus(qc_status)
            clauses.append("a.qc_status = ?")
            params.append(st.value)

        rows = self.db.fetchall(
            f"""
            SELECT a.id, a.rel_path, a.format, a.duration_ms, a.qc_status,
                   a.qc_summary_json, a.approval_status, a.created_at
            FROM artifact a
            WHERE {' AND '.join(clauses)}
            ORDER BY a.created_at ASC, a.id ASC
            """,
            params,
        )
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["qc_summary"] = (
                    json.loads(str(item["qc_summary_json"])) if item["qc_summary_json"] else {}
                )
            except json.JSONDecodeError:
                item["qc_summary"] = {}
            out.append(item)
        return out

    def approve_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        *,
        allow_warning: bool = True,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        """Approve a delivery artifact (enforcing QC gating) and promote linked render jobs."""
        with self.db.transaction():
            self._require_delivery(artifact_id, verify=True)
            result = QCPipeline(self.db).approve_artifact(
                artifact_id, reviewed_by, allow_warning=allow_warning,
                override_reason=override_reason,
            )
            self.db.execute(
                """
                UPDATE render_job SET state = ?, updated_at = ?
                WHERE project_id = ? AND delivery_artifact_id = ? AND state = ?
                """,
                (JobState.APPROVED.value, utc_now_iso(), self.project_id, artifact_id,
                 JobState.SUCCEEDED.value),
            )
            return result

    def reject_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        reason: str,
    ) -> dict[str, Any]:
        """Mark an artifact rejected with reviewer provenance."""
        with self.db.transaction():
            self._require_delivery(artifact_id)
            return QCPipeline(self.db).reject_artifact(artifact_id, reviewed_by, reason)

    def approve_passing_artifacts(
        self,
        reviewed_by: str,
        *,
        allow_warning: bool = True,
    ) -> dict[str, Any]:
        """Approve eligible drafts linked to current jobs, preserving all human decisions."""
        statuses = (
            (QCStatus.PASSED.value, QCStatus.WARNING.value)
            if allow_warning
            else (QCStatus.PASSED.value,)
        )
        placeholders = ",".join("?" for _ in statuses)
        active_delivery = """
            FROM render_job rj
            JOIN artifact a ON a.id = rj.delivery_artifact_id AND a.project_id = rj.project_id
            WHERE rj.project_id = ? AND rj.state = ? AND a.kind = 'delivery'
        """
        approved_ids: list[str] = []
        with self.db.transaction():
            rows = self.db.fetchall(
                f"""
                SELECT DISTINCT a.id, a.created_at {active_delivery}
                  AND a.qc_status IN ({placeholders})
                  AND a.approval_status = ?
                ORDER BY a.created_at ASC, a.id ASC
                """,
                [self.project_id, JobState.SUCCEEDED.value, *statuses, ApprovalStatus.DRAFT.value],
            )
            for row in rows:
                aid = str(row["id"])
                self.approve_artifact(aid, reviewed_by, allow_warning=allow_warning)
                approved_ids.append(aid)

            failed_row = self.db.fetchone(
                f"SELECT COUNT(DISTINCT a.id) AS cnt {active_delivery} AND a.qc_status = ?",
                (self.project_id, JobState.SUCCEEDED.value, QCStatus.FAILED.value),
            )
        return {
            "approved_count": len(approved_ids),
            "approved_artifact_ids": approved_ids,
            "skipped_failed_count": int(failed_row["cnt"]) if failed_row else 0,
        }

    # ------------------------------------------------------------------
    # Export, validation, ZIP packaging, and backup-safe installation
    # ------------------------------------------------------------------

    def build_export(
        self,
        adapter_id: str | None = None,
        *,
        locale: str | None = None,
        allow_partial: bool = False,
        max_package_bytes: int | None = None,
        known_limitations: Sequence[str] = (),
        max_module_clips: int | None = None,
        max_module_audio_bytes: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> dict[str, Any]:
        """Build a staged VoiceOver module, validate it strictly, and record it in SQLite.

        With a module limit, a larger pack is divided into several modules.
        """
        resolved_adapter_id = adapter_id or default_adapter_id_for_flavor(self.config.game_flavor)
        adapter = get_export_adapter(resolved_adapter_id)
        staging_result = adapter.stage_build(
            self.db,
            self._artifact_store,
            self.project_id,
            self._paths.staging_dir,
            locale=locale or self.config.locale,
            allow_partial=allow_partial,
            recipe_registry=self.recipe_registry,
            known_limitations=known_limitations,
            max_module_clips=max_module_clips,
            max_module_audio_bytes=max_module_audio_bytes,
        )

        validator = StagingValidator(
            max_package_bytes=max_package_bytes,
            recipe_registry=self.recipe_registry,
            tools=tools,
        )
        validation_report = validator.validate(
            staging_result.staging_dir,
            max_package_bytes=max_package_bytes,
        )

        snapshot_ids = sorted({rec.source_id for rec in staging_result.records if rec.source_id})
        now = utc_now_iso()
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO export_build (
                    id, project_id, adapter_id, game_flavor, locale,
                    corpus_snapshot_ids_json, validation_status, validation_report_json,
                    manifest_sha256, output_path, zip_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    staging_result.build_id,
                    self.project_id,
                    staging_result.adapter_id,
                    staging_result.game_flavor,
                    staging_result.locale,
                    canonical_json(snapshot_ids),
                    "passed" if validation_report.passed else "failed",
                    canonical_json(validation_report.to_dict()),
                    staging_result.manifest_sha256,
                    str(staging_result.staging_dir),
                    now,
                ),
            )

        if not validation_report.passed:
            raise ExportValidationError(
                f"Staged export build {staging_result.build_id!r} failed validation: "
                f"{', '.join(validation_report.error_codes)}",
                error_codes=validation_report.error_codes,
            )

        return {
            **staging_result.to_dict(),
            "validation_status": "passed",
            "validation_report": validation_report.to_dict(),
        }

    def validate_staging(
        self,
        staging_dir: Path | str,
        *,
        max_package_bytes: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> ValidationReport:
        """Run strict `StagingValidator` checks on a staged VoiceOver module directory."""
        validator = StagingValidator(
            max_package_bytes=max_package_bytes,
            recipe_registry=self.recipe_registry,
            tools=tools,
        )
        return validator.validate(staging_dir, max_package_bytes=max_package_bytes)

    def _require_export_build(self, build_id: str) -> dict[str, Any]:
        row = self.db.fetchone(
            "SELECT * FROM export_build WHERE project_id = ? AND id = ?",
            (self.project_id, build_id),
        )
        if row is None:
            raise KeyError(f"Export build not found: {build_id!r}")
        build = dict(row)
        if build["validation_status"] != "passed" or not build["output_path"]:
            raise ExportValidationError("Export build has not passed staging validation")
        spec = get_export_adapter(str(build["adapter_id"])).spec
        root = self._paths.staging_dir / build_id
        output = Path(str(build["output_path"])).resolve()
        modules = module_dirs(output)
        # A build is one module, or the folder around all modules of a divided pack.
        expected = output == root / spec.module_name or (
            output == root and modules != (output,)
        )
        manifests = [module / MANIFEST_PATH for module in modules]
        if (
            not expected
            or any(not m.is_file() or m.resolve() != m for m in manifests)
            or staged_digest(output) != build["manifest_sha256"]
        ):
            raise ExportValidationError(
                "Staged export differs from the recorded build. Create a fresh export.",
                error_codes=("VAL_MANIFEST_MISMATCH",),
            )
        records, *_ = query_approved_export_records(
            db=self.db,
            artifact_store=self._artifact_store,
            project_id=self.project_id,
            spec=spec,
            locale=str(build["locale"]),
        )
        if not all(
            approvals_still_current(load_manifest(module), self.db, self.project_id, records)
            for module in modules
        ):
            raise ExportValidationError(
                "Export approvals have changed. Review the current takes and rebuild.",
                error_codes=("VAL_APPROVAL_CHANGED",),
            )
        return build

    def package_export(
        self,
        build_id: str,
        out_zip: Path | str,
        *,
        max_package_bytes: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> Path:
        """Validate a recorded export build and package it into a deterministic ZIP archive.

        A divided build is packaged as a folder with one archive per module.
        """
        build = self._require_export_build(build_id)
        if not build["output_path"]:
            raise RemakerError(f"Export build {build_id!r} has no staged output_path")
        validator = StagingValidator(
            max_package_bytes=max_package_bytes,
            recipe_registry=self.recipe_registry,
            tools=tools,
        )
        zip_path = package_export_zip(
            Path(str(build["output_path"])),
            Path(out_zip),
            validator=validator,
            max_package_bytes=max_package_bytes,
        )
        with self.db.transaction():
            self.db.execute(
                "UPDATE export_build SET zip_path = ? WHERE id = ?",
                (str(zip_path), build_id),
            )
        return zip_path

    def check_export_with_player(
        self, build_id: str, player_dir: Path | str
    ) -> dict[str, Any]:
        """Ask a local copy of the VoiceOver player for every line of a recorded build."""
        build = self._require_export_build(build_id)
        return probe_player(str(build["output_path"]), player_dir).to_dict()

    def bundle_export(
        self,
        build_id: str,
        player_dir: Path | str,
        out_zip: Path | str,
        *,
        addons: Sequence[Path | str] = (),
        max_package_bytes: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> dict[str, Any]:
        """Write the player and all modules of a recorded build into one local ZIP."""
        build = self._require_export_build(build_id)
        validator = StagingValidator(
            max_package_bytes=max_package_bytes, recipe_registry=self.recipe_registry, tools=tools,
        )
        return write_bundle(
            str(build["output_path"]), player_dir, out_zip, addons=addons, validator=validator,
        )

    def install_export(
        self,
        build_id: str,
        addons_dir: Path | str,
        *,
        backup_dir: Path | str | None = None,
        receipt_dir: Path | str | None = None,
        use_symlink: bool = False,
        keep_staging: bool = True,
        max_package_bytes: int | None = None,
        tools: FFmpegTools | None = None,
    ) -> InstallReceipt:
        """Validate and atomically install a recorded export build into a WoW AddOns directory."""
        build = self._require_export_build(build_id)
        if not build["output_path"]:
            raise RemakerError(f"Export build {build_id!r} has no staged output_path")

        resolved_backup = (
            Path(backup_dir) if backup_dir is not None else (self._paths.exports_dir / "backups")
        )
        resolved_receipt = (
            Path(receipt_dir)
            if receipt_dir is not None
            else (self._paths.exports_dir / "receipts")
        )

        validator = StagingValidator(
            max_package_bytes=max_package_bytes,
            recipe_registry=self.recipe_registry,
            tools=tools,
        )
        return install_addon_module(
            Path(str(build["output_path"])),
            Path(addons_dir),
            resolved_backup,
            resolved_receipt,
            validator=validator,
            max_package_bytes=max_package_bytes,
            use_symlink=use_symlink,
            build_id=build_id,
            keep_staging=keep_staging,
        )

    def list_exports(self) -> list[dict[str, Any]]:
        """List recorded export builds for this project ordered newest first."""
        rows = self.db.fetchall(
            """
            SELECT * FROM export_build
            WHERE project_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (self.project_id,),
        )
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["validation_report"] = json.loads(str(item["validation_report_json"]))
            except json.JSONDecodeError:
                item["validation_report"] = {}
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Multi-engine TTS bake-off evaluation
    # ------------------------------------------------------------------

    def run_bakeoff(
        self,
        *,
        eval_corpus_path: Path | str | None = None,
        watchlist_path: Path | str | None = None,
        engines: Mapping[str, TTSProvider] | None = None,
        seeds: Sequence[int] = DEFAULT_BAKEOFF_SEEDS,
        output_dir: Path | str | None = None,
        mastering_preset_id: str | None = None,
        asr_provider: ASRProvider | None = None,
        max_items: int | None = None,
        item_ids: Sequence[str] | None = None,
        tools: FFmpegTools | None = None,
        max_workers: int | None = None,
    ) -> BakeoffReport:
        """Run a multi-seed evaluation bake-off and emit blind A/B HTML/JSON review bundles."""
        repo_root = find_repo_root()
        corpus_file = (
            Path(eval_corpus_path)
            if eval_corpus_path is not None
            else repo_root / "fixtures" / "bakeoff_eval" / "eval_corpus.json"
        )
        wl_file = (
            Path(watchlist_path)
            if watchlist_path is not None
            else repo_root / "fixtures" / "bakeoff_eval" / "entity_watchlist.json"
        )

        active_engines: Mapping[str, TTSProvider]
        if engines is not None:
            active_engines = engines
        else:
            active_engines = {
                "synthetic-44k": SyntheticTTSProvider(
                    provider_id="synthetic-44k",
                    model_revision="synthetic-v1-44k",
                    sample_rate_hz=44100,
                ),
                "synthetic-24k": SyntheticTTSProvider(
                    provider_id="synthetic-24k",
                    model_revision="synthetic-v1-24k",
                    sample_rate_hz=24000,
                ),
            }

        preset = get_preset(mastering_preset_id or self.config.default_mastering_preset)
        out_dir = (
            Path(output_dir)
            if output_dir is not None
            else self._paths.exports_dir / f"bakeoff-{uuid.uuid4().hex[:8]}"
        )
        runner = BakeoffRunner(
            preset=preset,
            asr_provider=asr_provider,
            tools=tools,
        )
        return runner.run(
            eval_corpus_path=corpus_file,
            engines=active_engines,
            output_dir=out_dir,
            watchlist_path=wl_file,
            seeds=seeds,
            max_items=max_items,
            item_ids=item_ids,
            max_workers=max_workers,
        )


__all__ = ["StudioService"]
