"""Initial canonical SQLite schema (version 1) for WOW Voice Remaker."""

from __future__ import annotations

VERSION = 1
NAME = "initial_schema"

SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS project (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    game_flavor TEXT NOT NULL,
    build_family TEXT NOT NULL,
    expansion TEXT NOT NULL,
    locale TEXT NOT NULL,
    root_path TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_source (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    adapter_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_url TEXT,
    upstream_revision TEXT NOT NULL,
    game_flavor TEXT NOT NULL,
    locale TEXT NOT NULL,
    import_sha256 TEXT NOT NULL,
    license_notes TEXT NOT NULL,
    copyright_notes TEXT,
    raw_snapshot_path TEXT,
    stats_json TEXT NOT NULL,
    imported_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS npc (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    game_flavor TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id INTEGER NOT NULL,
    locale TEXT NOT NULL,
    name TEXT NOT NULL,
    subname TEXT,
    display_ids_json TEXT,
    race TEXT,
    sex TEXT,
    faction TEXT,
    rank TEXT,
    zones_json TEXT,
    factual_meta_json TEXT,
    inferred_brief_json TEXT,
    source_id TEXT NOT NULL REFERENCES corpus_source(id),
    UNIQUE(project_id, game_flavor, entity_type, entity_id, locale)
);

CREATE TABLE IF NOT EXISTS utterance (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    game_flavor TEXT NOT NULL,
    locale TEXT NOT NULL,
    content_type TEXT NOT NULL,
    source_identifier TEXT NOT NULL,
    npc_id TEXT REFERENCES npc(id),
    speaker_key TEXT NOT NULL,
    source_text TEXT NOT NULL,
    source_text_sha256 TEXT NOT NULL,
    raw_payload_json TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES corpus_source(id),
    created_at TEXT NOT NULL,
    UNIQUE(project_id, game_flavor, locale, content_type, source_identifier, speaker_key)
);

CREATE TRIGGER IF NOT EXISTS trg_utterance_source_text_immutable
BEFORE UPDATE ON utterance
FOR EACH ROW
WHEN NEW.source_text IS NOT OLD.source_text
  OR NEW.source_text_sha256 IS NOT OLD.source_text_sha256
BEGIN
    SELECT RAISE(ABORT, 'utterance.source_text is immutable');
END;

CREATE TABLE IF NOT EXISTS utterance_revision (
    id TEXT PRIMARY KEY,
    utterance_id TEXT NOT NULL REFERENCES utterance(id),
    revision_number INTEGER NOT NULL,
    spoken_text TEXT NOT NULL,
    spoken_text_sha256 TEXT NOT NULL,
    ruleset_version TEXT NOT NULL,
    llm_model_id TEXT,
    delivery_plan_json TEXT NOT NULL,
    transformation_log_json TEXT NOT NULL,
    dynamic_var_status TEXT NOT NULL,
    confidence REAL,
    evidence_json TEXT,
    approval_status TEXT NOT NULL,
    reviewed_by TEXT,
    reviewed_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(utterance_id, revision_number)
);

CREATE TABLE IF NOT EXISTS voice_profile (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    slug TEXT NOT NULL,
    version INTEGER NOT NULL,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    archetype_id TEXT,
    creation_method TEXT NOT NULL,
    rights_status TEXT NOT NULL,
    consent_notes TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    reference_audio_sha256 TEXT,
    reference_transcript TEXT,
    design_instruction TEXT,
    reusable_prompt_sha256 TEXT,
    supported_languages_json TEXT NOT NULL,
    profile_revision_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    replaced_by_profile_id TEXT REFERENCES voice_profile(id),
    reviewed_by TEXT,
    approved_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, slug, version)
);

CREATE TABLE IF NOT EXISTS voice_delivery_anchor (
    id TEXT PRIMARY KEY,
    voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id),
    delivery_label TEXT NOT NULL,
    reference_audio_sha256 TEXT,
    style_params_json TEXT NOT NULL,
    UNIQUE(voice_profile_id, delivery_label)
);

CREATE TABLE IF NOT EXISTS voice_assignment (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    scope_type TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id),
    priority INTEGER NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    reason TEXT,
    assigned_by TEXT,
    assigned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    kind TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    format TEXT NOT NULL,
    sample_rate_hz INTEGER,
    channels INTEGER,
    duration_ms INTEGER,
    qc_status TEXT NOT NULL,
    qc_summary_json TEXT,
    approval_status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS render_job (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    utterance_revision_id TEXT NOT NULL REFERENCES utterance_revision(id),
    voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id),
    provider_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    generation_params_json TEXT NOT NULL,
    mastering_preset_id TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    state TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    lease_owner TEXT,
    lease_expires_at TEXT,
    error_code TEXT,
    error_message TEXT,
    master_artifact_id TEXT REFERENCES artifact(id),
    delivery_artifact_id TEXT REFERENCES artifact(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qc_result (
    id TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifact(id),
    check_category TEXT NOT NULL,
    check_code TEXT NOT NULL,
    passed INTEGER NOT NULL,
    severity TEXT NOT NULL,
    measured_value TEXT,
    threshold_value TEXT,
    details_json TEXT,
    checked_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS export_build (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    adapter_id TEXT NOT NULL,
    game_flavor TEXT NOT NULL,
    locale TEXT NOT NULL,
    corpus_snapshot_ids_json TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    validation_report_json TEXT NOT NULL,
    manifest_sha256 TEXT,
    output_path TEXT,
    zip_path TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pronunciation_entry (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    locale TEXT NOT NULL,
    term TEXT NOT NULL,
    spoken_form TEXT NOT NULL,
    ipa TEXT,
    case_sensitive INTEGER NOT NULL DEFAULT 0,
    whole_word INTEGER NOT NULL DEFAULT 1,
    watchlist INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, locale, term)
);

CREATE TABLE IF NOT EXISTS reconciliation_conflict (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    entity_kind TEXT NOT NULL,
    canonical_key TEXT NOT NULL,
    field_name TEXT NOT NULL,
    existing_source_id TEXT NOT NULL REFERENCES corpus_source(id),
    existing_value TEXT,
    incoming_source_id TEXT NOT NULL REFERENCES corpus_source(id),
    incoming_value TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    winning_source_id TEXT REFERENCES corpus_source(id),
    resolved_value TEXT,
    resolution_note TEXT,
    resolved_by TEXT,
    resolved_at TEXT,
    detected_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS display_model_map (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES project(id),
    game_flavor TEXT NOT NULL,
    display_id INTEGER NOT NULL,
    race TEXT NOT NULL,
    sex TEXT NOT NULL,
    map_version TEXT NOT NULL,
    source_notes TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, game_flavor, display_id, map_version)
);

CREATE INDEX IF NOT EXISTS idx_corpus_source_project
    ON corpus_source(project_id, game_flavor, locale);

CREATE INDEX IF NOT EXISTS idx_npc_project_flavor
    ON npc(project_id, game_flavor, entity_type, entity_id);

CREATE INDEX IF NOT EXISTS idx_npc_race_sex
    ON npc(project_id, race, sex);

CREATE INDEX IF NOT EXISTS idx_utterance_project_speaker
    ON utterance(project_id, speaker_key);

CREATE INDEX IF NOT EXISTS idx_utterance_npc
    ON utterance(npc_id);

CREATE INDEX IF NOT EXISTS idx_utterance_source
    ON utterance(source_id);

CREATE INDEX IF NOT EXISTS idx_utterance_rev_utterance
    ON utterance_revision(utterance_id, revision_number);

CREATE INDEX IF NOT EXISTS idx_utterance_rev_approval
    ON utterance_revision(approval_status);

CREATE INDEX IF NOT EXISTS idx_voice_profile_project_status
    ON voice_profile(project_id, status);

CREATE INDEX IF NOT EXISTS idx_voice_profile_archetype
    ON voice_profile(project_id, archetype_id);

CREATE INDEX IF NOT EXISTS idx_voice_assignment_lookup
    ON voice_assignment(project_id, scope_type, scope_key, active);

CREATE INDEX IF NOT EXISTS idx_voice_assignment_profile
    ON voice_assignment(voice_profile_id, active);

CREATE INDEX IF NOT EXISTS idx_render_job_cache_key
    ON render_job(project_id, cache_key);

CREATE INDEX IF NOT EXISTS idx_render_job_state
    ON render_job(project_id, state);

CREATE INDEX IF NOT EXISTS idx_render_job_lease
    ON render_job(state, lease_expires_at);

CREATE INDEX IF NOT EXISTS idx_render_job_revision
    ON render_job(utterance_revision_id);

CREATE INDEX IF NOT EXISTS idx_artifact_project_kind
    ON artifact(project_id, kind);

CREATE INDEX IF NOT EXISTS idx_artifact_sha256
    ON artifact(sha256);

CREATE INDEX IF NOT EXISTS idx_artifact_qc_approval
    ON artifact(project_id, qc_status, approval_status);

CREATE INDEX IF NOT EXISTS idx_qc_result_artifact
    ON qc_result(artifact_id, passed);

CREATE INDEX IF NOT EXISTS idx_export_build_project
    ON export_build(project_id, created_at);

CREATE INDEX IF NOT EXISTS idx_pronunciation_project_locale
    ON pronunciation_entry(project_id, locale);

CREATE INDEX IF NOT EXISTS idx_conflict_project_status
    ON reconciliation_conflict(project_id, status);

CREATE INDEX IF NOT EXISTS idx_display_model_lookup
    ON display_model_map(project_id, game_flavor, display_id);
"""
