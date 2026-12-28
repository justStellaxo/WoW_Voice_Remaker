"""Voice profile registry, fantasy archetype catalog loader, and provenance enforcement."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from wow_voice_remaker.config import default_recipes_dir
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    AssignmentScope,
    CreationMethod,
    ProfileStatus,
    ProvenanceError,
    RecipeValidationError,
    RemakerError,
    VoiceArchetype,
    canonical_json,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.recipes.registry import load_archetypes

DELIVERY_ANCHOR_LABELS: frozenset[str] = frozenset(
    {"neutral", "warm", "angry", "sad", "urgent", "mysterious"}
)

_ALLOWED_SEXES: frozenset[str] = frozenset({"male", "female", "neutral"})
_ALLOWED_AGE_BANDS: frozenset[str] = frozenset({"young", "adult", "elderly"})
_ALLOWED_PITCHES: frozenset[str] = frozenset({"low", "mid", "high"})
_ALLOWED_TEXTURES: frozenset[str] = frozenset({"smooth", "rough", "breathy", "resonant"})
_ALLOWED_PACES: frozenset[str] = frozenset({"slow", "measured", "brisk"})

_VERIFIED_RIGHTS_STATUSES: frozenset[str] = frozenset(
    {
        "original_design", "contributor_consented", "licensed", "provider_authorized",
        "verified", "authorized", "consented", "cleared", "public_domain",
    }
)

_CLONING_METHODS: frozenset[CreationMethod] = frozenset(
    {CreationMethod.CONTRIBUTOR_SELF, CreationMethod.LICENSED_DATASET}
)

_DEFAULT_CATALOG_CONSENT_NOTE = (
    "Original rights-free fantasy archetype voice design from recipes/archetypes.json; "
    "no real actor imitation or copyrighted character likeness."
)


class VoiceLineageError(RemakerError):
    """Raised when replacement lineage is cyclic, broken, or retired without a successor."""


def load_archetypes_catalog(path: Path | str | None = None) -> list[VoiceArchetype]:
    """Load and strictly validate an original fantasy voice archetype catalog JSON file."""
    file_path = (
        Path(path).expanduser()
        if path is not None
        else default_recipes_dir() / "archetypes.json"
    )
    archetypes = list(load_archetypes(file_path))
    if not archetypes:
        raise RecipeValidationError(f"Archetype catalog {file_path} must not be empty")

    for archetype in archetypes:
        ctx = f"archetypes[{archetype.id}]"
        if archetype.sex not in _ALLOWED_SEXES:
            raise RecipeValidationError(
                f"{ctx}: invalid sex {archetype.sex!r}; expected one of {sorted(_ALLOWED_SEXES)}"
            )
        if archetype.age_band not in _ALLOWED_AGE_BANDS:
            raise RecipeValidationError(
                f"{ctx}: invalid age_band {archetype.age_band!r}; "
                f"expected one of {sorted(_ALLOWED_AGE_BANDS)}"
            )
        if archetype.pitch not in _ALLOWED_PITCHES:
            raise RecipeValidationError(
                f"{ctx}: invalid pitch {archetype.pitch!r}; "
                f"expected one of {sorted(_ALLOWED_PITCHES)}"
            )
        if archetype.texture not in _ALLOWED_TEXTURES:
            raise RecipeValidationError(
                f"{ctx}: invalid texture {archetype.texture!r}; "
                f"expected one of {sorted(_ALLOWED_TEXTURES)}"
            )
        if archetype.pace not in _ALLOWED_PACES:
            raise RecipeValidationError(
                f"{ctx}: invalid pace {archetype.pace!r}; expected one of {sorted(_ALLOWED_PACES)}"
            )
        if archetype.priority < 0:
            raise RecipeValidationError(
                f"{ctx}: priority must be >= 0, got {archetype.priority}"
            )
        if len(archetype.design_prompt.strip()) < 10:
            raise RecipeValidationError(
                f"{ctx}: design_prompt must be at least 10 characters"
            )

    return archetypes


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _normalize_languages(languages: Sequence[str]) -> list[str]:
    if not languages:
        raise ValueError("supported_languages must contain at least one language code")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in languages:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid language code: {item!r}")
        lang = item.strip()
        if lang not in seen:
            seen.add(lang)
            cleaned.append(lang)
    return sorted(cleaned)


def compute_profile_revision_hash(
    *,
    provider_id: str,
    model_revision: str,
    archetype_id: str | None = None,
    reference_audio_sha256: str | None = None,
    reference_transcript: str | None = None,
    design_instruction: str | None = None,
    reusable_prompt_sha256: str | None = None,
    supported_languages: Sequence[str] = ("enUS",),
    delivery_anchors: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash over acoustic/identity fields only.

    Intentionally excludes non-acoustic metadata (`display_name`, `description`,
    `rights_status`, `consent_notes`, `reviewed_by`, `approved_at`, `status`,
    `version`, `id`) so cosmetic notes edits do not invalidate audio caches.
    """
    normalized_anchors: dict[str, dict[str, Any]] = {}
    if delivery_anchors:
        for label in sorted(delivery_anchors.keys()):
            anchor = delivery_anchors[label]
            normalized_anchors[str(label).strip().lower()] = {
                "reference_audio_sha256": _normalize_optional_text(
                    anchor.get("reference_audio_sha256")
                ),
                "style_params": dict(anchor.get("style_params") or {}),
            }

    payload = {
        "archetype_id": _normalize_optional_text(archetype_id),
        "delivery_anchors": normalized_anchors,
        "design_instruction": _normalize_optional_text(design_instruction),
        "model_revision": model_revision.strip(),
        "provider_id": provider_id.strip(),
        "reference_audio_sha256": _normalize_optional_text(reference_audio_sha256),
        "reference_transcript": _normalize_optional_text(reference_transcript),
        "reusable_prompt_sha256": _normalize_optional_text(reusable_prompt_sha256),
        "supported_languages": _normalize_languages(supported_languages),
    }
    return sha256_text(canonical_json(payload))


def _coerce_creation_method(raw: CreationMethod | str) -> CreationMethod:
    if isinstance(raw, CreationMethod):
        return raw
    if not isinstance(raw, str):
        raise ProvenanceError(f"Invalid creation_method type: {type(raw).__name__}")
    try:
        return CreationMethod(raw.strip())
    except ValueError as exc:
        valid = ", ".join(m.value for m in CreationMethod)
        raise ProvenanceError(
            f"Unsupported creation_method {raw!r}; expected one of: {valid}"
        ) from exc


def _coerce_profile_status(raw: ProfileStatus | str) -> ProfileStatus:
    if isinstance(raw, ProfileStatus):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"Invalid profile status type: {type(raw).__name__}")
    return ProfileStatus(raw.strip())


def verified_rights_status(value: object) -> bool:
    """Check the same set of documented rights for local and exported profiles."""
    return isinstance(value, str) and value.strip().lower() in _VERIFIED_RIGHTS_STATUSES


def _validate_approval_provenance(
    *,
    creation_method: CreationMethod,
    rights_status: str,
    consent_notes: str,
    reference_audio_sha256: str | None,
    reference_transcript: str | None,
    design_instruction: str | None,
    reviewed_by: str | None,
    reusable_prompt_sha256: str | None,
) -> None:
    if not isinstance(reviewed_by, str) or not reviewed_by.strip():
        raise ProvenanceError("Approval requires a non-empty reviewed_by identifier")

    if not verified_rights_status(rights_status):
        raise ProvenanceError(
            "Cannot approve voice profile with missing or unverified rights_status "
            f"({rights_status!r})"
        )

    if not isinstance(consent_notes, str) or not consent_notes.strip():
        raise ProvenanceError(
            "Cannot approve voice profile without non-empty consent_notes provenance"
        )

    for digest in (reference_audio_sha256, reusable_prompt_sha256):
        if digest is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ProvenanceError("Voice reference and prompt hashes must be SHA-256 digests")
    if (
        rights_status.strip().lower() == "original_design"
        and creation_method != CreationMethod.VOICE_DESIGN
    ):
        raise ProvenanceError("Only a designed voice may declare original_design rights")

    if creation_method in _CLONING_METHODS:
        if not _normalize_optional_text(reference_audio_sha256):
            raise ProvenanceError(
                f"Creation method {creation_method.value!r} requires reference_audio_sha256 "
                "before approval"
            )
        if not _normalize_optional_text(reference_transcript):
            raise ProvenanceError(
                f"Creation method {creation_method.value!r} requires reference_transcript "
                "before approval"
            )

    if creation_method == CreationMethod.VOICE_DESIGN:
        if not _normalize_optional_text(design_instruction) and not _normalize_optional_text(
            reference_audio_sha256
        ):
            raise ProvenanceError(
                "Voice design profile requires design_instruction or reference_audio_sha256 "
                "before approval"
            )


def voice_is_eligible(profile: Mapping[str, Any], *, allow_preview: bool = False) -> bool:
    """Check current provenance even for approvals made by earlier versions."""
    preview = (
        allow_preview
        and profile["status"] == ProfileStatus.DRAFT
        and profile["creation_method"] == CreationMethod.VOICE_DESIGN
        and not profile["reference_audio_sha256"]
        and not profile["reusable_prompt_sha256"]
    )
    if not preview and (profile["status"] != ProfileStatus.APPROVED or not profile["approved_at"]):
        return False
    try:
        _validate_approval_provenance(
            creation_method=CreationMethod(profile["creation_method"]),
            rights_status=profile["rights_status"],
            consent_notes=profile["consent_notes"],
            reference_audio_sha256=profile["reference_audio_sha256"],
            reusable_prompt_sha256=profile["reusable_prompt_sha256"],
            reference_transcript=profile["reference_transcript"],
            design_instruction=profile["design_instruction"],
            reviewed_by="preview" if preview else profile["reviewed_by"],
        )
    except (ValueError, TypeError, ProvenanceError):
        return False
    return True


class VoiceRegistry:
    """SQLite-backed CRUD, versioning, provenance gate, and delivery anchor manager."""

    def __init__(self, db: ProjectDatabase) -> None:
        self.db = db

    def _load_anchors_map(self, profile_id: str) -> dict[str, dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT id, voice_profile_id, delivery_label, reference_audio_sha256, style_params_json
            FROM voice_delivery_anchor
            WHERE voice_profile_id = ?
            ORDER BY delivery_label ASC
            """,
            (profile_id,),
        )
        anchors: dict[str, dict[str, Any]] = {}
        for row in rows:
            style_params = json.loads(row["style_params_json"])
            anchors[str(row["delivery_label"])] = {
                "id": str(row["id"]),
                "voice_profile_id": str(row["voice_profile_id"]),
                "delivery_label": str(row["delivery_label"]),
                "reference_audio_sha256": row["reference_audio_sha256"],
                "style_params_json": str(row["style_params_json"]),
                "style_params": style_params,
            }
        return anchors

    def _hydrate_profile(self, row: Any) -> dict[str, Any]:
        record = dict(row)
        record["supported_languages"] = json.loads(record["supported_languages_json"])
        record["delivery_anchors"] = self._load_anchors_map(str(record["id"]))
        return record

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        row = self.db.fetchone("SELECT * FROM voice_profile WHERE id = ?", (profile_id,))
        return self._hydrate_profile(row) if row is not None else None

    def require_profile(self, profile_id: str) -> dict[str, Any]:
        profile = self.get_profile(profile_id)
        if profile is None:
            raise KeyError(f"Voice profile not found: {profile_id!r}")
        return profile

    def get_profile_by_slug(
        self,
        project_id: str,
        slug: str,
        *,
        version: int | None = None,
    ) -> dict[str, Any] | None:
        if version is not None:
            row = self.db.fetchone(
                "SELECT * FROM voice_profile WHERE project_id = ? AND slug = ? AND version = ?",
                (project_id, slug, version),
            )
        else:
            row = self.db.fetchone(
                """
                SELECT * FROM voice_profile
                WHERE project_id = ? AND slug = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (project_id, slug),
            )
        return self._hydrate_profile(row) if row is not None else None

    def list_profiles(
        self,
        project_id: str,
        *,
        status: ProfileStatus | str | None = None,
        archetype_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(_coerce_profile_status(status).value)
        if archetype_id is not None:
            clauses.append("archetype_id = ?")
            params.append(archetype_id)

        sql = (
            "SELECT * FROM voice_profile WHERE "
            + " AND ".join(clauses)
            + " ORDER BY slug ASC, version ASC"
        )
        return [self._hydrate_profile(row) for row in self.db.fetchall(sql, params)]

    def create_profile(
        self,
        project_id: str,
        *,
        slug: str,
        display_name: str,
        description: str = "",
        creation_method: CreationMethod | str = CreationMethod.VOICE_DESIGN,
        rights_status: str = "unverified",
        consent_notes: str = "",
        provider_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        archetype_id: str | None = None,
        reference_audio_sha256: str | None = None,
        reference_transcript: str | None = None,
        design_instruction: str | None = None,
        reusable_prompt_sha256: str | None = None,
        supported_languages: Sequence[str] = ("enUS",),
        version: int = 1,
        profile_id: str | None = None,
        status: ProfileStatus | str = ProfileStatus.DRAFT,
        reviewed_by: str | None = None,
    ) -> dict[str, Any]:
        """Create and persist a voice profile with provenance validation and revision hashing."""
        clean_slug = slug.strip()
        if not clean_slug:
            raise ValueError("slug must be non-empty")
        clean_display_name = display_name.strip()
        if not clean_display_name:
            raise ValueError("display_name must be non-empty")
        if version < 1:
            raise ValueError(f"version must be >= 1, got {version}")
        clean_provider = provider_id.strip()
        clean_model_rev = model_revision.strip()
        if not clean_provider or not clean_model_rev:
            raise ValueError("provider_id and model_revision must be non-empty")
        if not isinstance(rights_status, str):
            raise ProvenanceError("rights_status must be a string")
        if not isinstance(consent_notes, str):
            raise ProvenanceError("consent_notes must be a string")

        method = _coerce_creation_method(creation_method)
        profile_status = _coerce_profile_status(status)
        if profile_status == ProfileStatus.RETIRED:
            raise ValueError("Cannot create a brand-new profile directly in 'retired' status")

        norm_langs = _normalize_languages(supported_languages)
        norm_archetype = _normalize_optional_text(archetype_id)
        norm_ref_sha = _normalize_optional_text(reference_audio_sha256)
        norm_ref_tx = _normalize_optional_text(reference_transcript)
        norm_design = _normalize_optional_text(design_instruction)
        norm_prompt_sha = _normalize_optional_text(reusable_prompt_sha256)

        approved_at: str | None = None
        clean_reviewer: str | None = None
        if profile_status == ProfileStatus.APPROVED:
            _validate_approval_provenance(
                creation_method=method,
                rights_status=rights_status,
                consent_notes=consent_notes,
                reference_audio_sha256=norm_ref_sha,
                reusable_prompt_sha256=norm_prompt_sha,
                reference_transcript=norm_ref_tx,
                design_instruction=norm_design,
                reviewed_by=reviewed_by,
            )
            approved_at = utc_now_iso()
            clean_reviewer = reviewed_by.strip() if reviewed_by else None

        rev_hash = compute_profile_revision_hash(
            provider_id=clean_provider,
            model_revision=clean_model_rev,
            archetype_id=norm_archetype,
            reference_audio_sha256=norm_ref_sha,
            reference_transcript=norm_ref_tx,
            design_instruction=norm_design,
            reusable_prompt_sha256=norm_prompt_sha,
            supported_languages=norm_langs,
            delivery_anchors=None,
        )

        new_id = profile_id.strip() if profile_id else f"vp-{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()

        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO voice_profile (
                    id, project_id, slug, version, display_name, description,
                    archetype_id, creation_method, rights_status, consent_notes,
                    provider_id, model_revision, reference_audio_sha256,
                    reference_transcript, design_instruction, reusable_prompt_sha256,
                    supported_languages_json, profile_revision_hash, status,
                    replaced_by_profile_id, reviewed_by, approved_at, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    new_id,
                    project_id,
                    clean_slug,
                    version,
                    clean_display_name,
                    description.strip(),
                    norm_archetype,
                    method.value,
                    rights_status.strip(),
                    consent_notes.strip(),
                    clean_provider,
                    clean_model_rev,
                    norm_ref_sha,
                    norm_ref_tx,
                    norm_design,
                    norm_prompt_sha,
                    canonical_json(norm_langs),
                    rev_hash,
                    profile_status.value,
                    None,
                    clean_reviewer,
                    approved_at,
                    now,
                ),
            )

        return self.require_profile(new_id)

    def _cancel_unfinished(self, profile_id: str) -> None:
        self.db.execute(
            """
            UPDATE render_job
            SET state = 'cancelled', lease_owner = NULL, lease_expires_at = NULL,
                error_code = 'E_VOICE_PROFILE_INVALIDATED',
                error_message = 'Voice authorization or status changed', updated_at = ?
            WHERE voice_profile_id = ? AND state IN ('pending', 'running', 'failed')
            """,
            (utc_now_iso(), profile_id),
        )

    def update_profile_metadata(
        self,
        profile_id: str,
        *,
        display_name: str | None = None,
        description: str | None = None,
        rights_status: str | None = None,
        consent_notes: str | None = None,
    ) -> dict[str, Any]:
        """Update non-acoustic metadata fields without changing `profile_revision_hash`."""
        with self.db.transaction():
            existing = self.require_profile(profile_id)
            new_display = (
                display_name.strip() if display_name is not None else str(existing["display_name"])
            )
            if not new_display:
                raise ValueError("display_name must be non-empty")
            new_desc = (
                description.strip() if description is not None else str(existing["description"])
            )
            new_rights = (
                rights_status.strip()
                if rights_status is not None
                else str(existing["rights_status"])
            )
            new_consent = (
                consent_notes.strip()
                if consent_notes is not None
                else str(existing["consent_notes"])
            )

            self.db.execute(
                """
                UPDATE voice_profile
                SET display_name = ?, description = ?, rights_status = ?, consent_notes = ?
                WHERE id = ?
                """,
                (new_display, new_desc, new_rights, new_consent, profile_id),
            )
            if new_rights != existing["rights_status"] or new_consent != existing["consent_notes"]:
                self.db.execute(
                    """
                    UPDATE voice_profile
                    SET status = 'draft', reviewed_by = NULL, approved_at = NULL
                    WHERE id = ? AND status = 'approved'
                    """,
                    (profile_id,),
                )
                self._cancel_unfinished(profile_id)
        return self.require_profile(profile_id)

    def approve_profile(self, profile_id: str, reviewed_by: str) -> dict[str, Any]:
        """Enforce provenance & consent rules and promote a profile to `approved`."""
        with self.db.transaction():
            profile = self.require_profile(profile_id)
            if profile["status"] == ProfileStatus.RETIRED.value:
                raise ProvenanceError(f"Cannot approve retired voice profile {profile_id!r}")

            method = _coerce_creation_method(profile["creation_method"])
            _validate_approval_provenance(
                creation_method=method,
                rights_status=str(profile["rights_status"]),
                consent_notes=str(profile["consent_notes"]),
                reference_audio_sha256=profile["reference_audio_sha256"],
                reference_transcript=profile["reference_transcript"],
                design_instruction=profile["design_instruction"],
                reusable_prompt_sha256=profile["reusable_prompt_sha256"],
                reviewed_by=reviewed_by,
            )

            now = utc_now_iso()
            self.db.execute(
                """
                UPDATE voice_profile
                SET status = ?, reviewed_by = ?, approved_at = ?
                WHERE id = ?
                """,
                (ProfileStatus.APPROVED.value, reviewed_by.strip(), now, profile_id),
            )
        return self.require_profile(profile_id)

    def retire_profile(
        self,
        profile_id: str,
        *,
        replaced_by_profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Mark a voice profile as retired and optionally link its replacement."""
        with self.db.transaction():
            profile = self.require_profile(profile_id)
            target_id = _normalize_optional_text(replaced_by_profile_id)

            if target_id is not None:
                if target_id == profile_id:
                    raise VoiceLineageError(
                        f"Voice profile {profile_id!r} cannot replace itself"
                    )
                target = self.require_profile(target_id)
                if target["project_id"] != profile["project_id"]:
                    raise VoiceLineageError(
                        f"Replacement profile {target_id!r} belongs to a different project"
                    )
                # Check that linking profile_id -> target_id does not create a cycle.
                visited: set[str] = {profile_id}
                cursor_id: str | None = target_id
                while cursor_id is not None:
                    if cursor_id in visited:
                        raise VoiceLineageError(
                            f"Linking {profile_id!r} -> {target_id!r} "
                            "would introduce a replacement cycle"
                        )
                    visited.add(cursor_id)
                    row = self.db.fetchone(
                        "SELECT replaced_by_profile_id FROM voice_profile WHERE id = ?",
                        (cursor_id,),
                    )
                    cursor_id = (
                        str(row["replaced_by_profile_id"])
                        if row and row["replaced_by_profile_id"]
                        else None
                    )

            self.db.execute(
                """
                UPDATE voice_profile
                SET status = ?, replaced_by_profile_id = ?
                WHERE id = ?
                """,
                (ProfileStatus.RETIRED.value, target_id, profile_id),
            )
            self._cancel_unfinished(profile_id)
        return self.require_profile(profile_id)

    def bump_profile(
        self,
        profile_id: str,
        *,
        retire_previous: bool = True,
        **updates: Any,
    ) -> dict[str, Any]:
        """Create version + 1 of a profile, recompute revision hash, and optionally retire prior."""
        allowed_updates = {
            "display_name",
            "description",
            "archetype_id",
            "creation_method",
            "rights_status",
            "consent_notes",
            "provider_id",
            "model_revision",
            "reference_audio_sha256",
            "reference_transcript",
            "design_instruction",
            "reusable_prompt_sha256",
            "supported_languages",
            "status",
            "reviewed_by",
            "profile_id",
        }
        unknown_keys = set(updates.keys()) - allowed_updates
        if unknown_keys:
            raise TypeError(f"Unknown bump_profile update fields: {sorted(unknown_keys)}")

        with self.db.transaction():
            prev = self.require_profile(profile_id)
            project_id = str(prev["project_id"])
            slug = str(prev["slug"])

            row = self.db.fetchone(
                """
                SELECT COALESCE(MAX(version), 0) AS max_ver
                FROM voice_profile
                WHERE project_id = ? AND slug = ?
                """,
                (project_id, slug),
            )
            next_version = (int(row["max_ver"]) if row is not None else int(prev["version"])) + 1

            new_status = updates.get("status", ProfileStatus.DRAFT)
            new_reviewed_by = updates.get("reviewed_by")
            new_profile = self.create_profile(
                project_id,
                slug=slug,
                version=next_version,
                display_name=updates.get("display_name", prev["display_name"]),
                description=updates.get("description", prev["description"]),
                archetype_id=updates.get("archetype_id", prev["archetype_id"]),
                creation_method=updates.get("creation_method", prev["creation_method"]),
                rights_status=updates.get("rights_status", prev["rights_status"]),
                consent_notes=updates.get("consent_notes", prev["consent_notes"]),
                provider_id=updates.get("provider_id", prev["provider_id"]),
                model_revision=updates.get("model_revision", prev["model_revision"]),
                reference_audio_sha256=updates.get(
                    "reference_audio_sha256", prev["reference_audio_sha256"]
                ),
                reference_transcript=updates.get(
                    "reference_transcript", prev["reference_transcript"]
                ),
                design_instruction=updates.get(
                    "design_instruction", prev["design_instruction"]
                ),
                reusable_prompt_sha256=updates.get(
                    "reusable_prompt_sha256", prev["reusable_prompt_sha256"]
                ),
                supported_languages=updates.get(
                    "supported_languages", prev["supported_languages"]
                ),
                profile_id=updates.get("profile_id"),
                status=new_status,
                reviewed_by=new_reviewed_by,
            )

            # Carry over existing delivery anchors onto the bumped version and refresh hash.
            prev_anchors: dict[str, dict[str, Any]] = prev["delivery_anchors"]
            if prev_anchors:
                for label, anchor in prev_anchors.items():
                    self.set_delivery_anchor(
                        new_profile["id"],
                        label,
                        reference_audio_sha256=anchor["reference_audio_sha256"],
                        style_params=anchor["style_params"],
                    )
                if new_profile["status"] == ProfileStatus.APPROVED:
                    # The explicit review of a new version includes its copied anchors.
                    self.approve_profile(new_profile["id"], reviewed_by=new_reviewed_by)

            if retire_previous:
                self.retire_profile(profile_id, replaced_by_profile_id=new_profile["id"])

        return self.require_profile(new_profile["id"])

    def set_delivery_anchor(
        self,
        profile_id: str,
        label: str,
        *,
        reference_audio_sha256: str | None = None,
        style_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Change the acoustic revision and invalidate its previous jobs atomically."""
        with self.db.transaction():
            profile = self.require_profile(profile_id)
            if profile["status"] == ProfileStatus.RETIRED.value:
                raise ValueError(
                    f"Cannot modify delivery anchors on retired profile {profile_id!r}"
                )

            norm_label = label.strip().lower()
            if norm_label not in DELIVERY_ANCHOR_LABELS:
                allowed = ", ".join(sorted(DELIVERY_ANCHOR_LABELS))
                raise ValueError(
                    f"Invalid delivery anchor label {label!r}; expected one of: {allowed}"
                )

            norm_ref_sha = _normalize_optional_text(reference_audio_sha256)
            if norm_ref_sha is not None:
                if not re.fullmatch(r"[a-fA-F0-9]{64}", norm_ref_sha):
                    raise ProvenanceError("Delivery anchor reference requires a SHA-256 digest")
                norm_ref_sha = norm_ref_sha.lower()
            params_dict = dict(style_params or {})
            for key in ("pace", "energy"):
                if key not in params_dict:
                    continue
                val = params_dict[key]
                if type(val) not in (int, float) or not math.isfinite(val):
                    raise ValueError(f"Delivery {key} must be a finite number")
                if key == "pace" and val <= 0:
                    raise ValueError("Delivery pace must be positive")
                if key == "energy" and not 0 <= val <= 1:
                    raise ValueError("Delivery energy must be between 0 and 1")
            for key in ("instruction", "style"):
                if key in params_dict and not isinstance(params_dict[key], str):
                    raise ValueError(f"Delivery {key} must be text")
            if "tags" in params_dict and (
                not isinstance(params_dict["tags"], (list, tuple))
                or not all(isinstance(tag, str) for tag in params_dict["tags"])
            ):
                raise ValueError("Delivery tags must be a list of strings")
            params_json = canonical_json(params_dict)
            anchor_id = f"vda-{uuid.uuid4().hex[:16]}"

            self.db.execute(
                """
                INSERT INTO voice_delivery_anchor (
                    id, voice_profile_id, delivery_label,
                    reference_audio_sha256, style_params_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(voice_profile_id, delivery_label) DO UPDATE SET
                    reference_audio_sha256 = excluded.reference_audio_sha256,
                    style_params_json = excluded.style_params_json
                """,
                (anchor_id, profile_id, norm_label, norm_ref_sha, params_json),
            )

            updated_anchors = self._load_anchors_map(profile_id)
            new_rev_hash = compute_profile_revision_hash(
                provider_id=str(profile["provider_id"]),
                model_revision=str(profile["model_revision"]),
                archetype_id=profile["archetype_id"],
                reference_audio_sha256=profile["reference_audio_sha256"],
                reference_transcript=profile["reference_transcript"],
                design_instruction=profile["design_instruction"],
                reusable_prompt_sha256=profile["reusable_prompt_sha256"],
                supported_languages=profile["supported_languages"],
                delivery_anchors=updated_anchors,
            )
            if new_rev_hash != profile["profile_revision_hash"]:
                self.db.execute(
                    """
                    UPDATE voice_profile
                    SET profile_revision_hash = ?, status = 'draft', reviewed_by = NULL,
                        approved_at = NULL
                    WHERE id = ?
                    """,
                    (new_rev_hash, profile_id),
                )
                self.db.execute(
                    """
                    UPDATE render_job
                    SET state = 'cancelled', lease_owner = NULL, lease_expires_at = NULL,
                        error_code = 'E_VOICE_PROFILE_INVALIDATED',
                        error_message = 'Voice delivery anchor changed', updated_at = ?
                    WHERE project_id = ? AND voice_profile_id = ? AND state != 'cancelled'
                    """,
                    (utc_now_iso(), profile["project_id"], profile_id),
                )
        return updated_anchors[norm_label]

    def get_delivery_anchors(self, profile_id: str) -> dict[str, dict[str, Any]]:
        self.require_profile(profile_id)
        return self._load_anchors_map(profile_id)

    def trace_replacement_lineage(
        self,
        profile_id: str,
    ) -> tuple[dict[str, Any], list[str]]:
        """Follow `replaced_by_profile_id` safely with cycle detection.

        Returns `(terminal_profile_dict, lineage_ids)`.
        """
        visited: set[str] = set()
        lineage: list[str] = []
        current_id = profile_id

        while True:
            if current_id in visited:
                cycle_path = " -> ".join([*lineage, current_id])
                raise VoiceLineageError(
                    f"Cycle detected in voice profile replacement chain: {cycle_path}"
                )
            visited.add(current_id)
            lineage.append(current_id)

            profile = self.get_profile(current_id)
            if profile is None:
                raise VoiceLineageError(
                    f"Broken voice profile replacement chain: profile {current_id!r} does not exist"
                )

            if profile["status"] != ProfileStatus.RETIRED.value:
                return profile, lineage

            next_id = profile["replaced_by_profile_id"]
            if not next_id:
                return profile, lineage
            current_id = str(next_id)

    def resolve_active_profile(self, profile_id: str) -> dict[str, Any]:
        """Resolve a profile ID to its active replacement, guarding against cycles or dead ends."""
        terminal, _ = self.trace_replacement_lineage(profile_id)
        if terminal["status"] == ProfileStatus.RETIRED.value:
            raise VoiceLineageError(
                f"Voice profile {terminal['id']!r} is retired with no active replacement"
            )
        return terminal

    def find_lineage_predecessors(self, profile_id: str) -> set[str]:
        """Return all profile IDs that transitively point to `profile_id` via replacement."""
        predecessors: set[str] = set()
        frontier = [profile_id]
        while frontier:
            current = frontier.pop()
            rows = self.db.fetchall(
                "SELECT id FROM voice_profile WHERE replaced_by_profile_id = ?",
                (current,),
            )
            for row in rows:
                pred_id = str(row["id"])
                if pred_id != profile_id and pred_id not in predecessors:
                    predecessors.add(pred_id)
                    frontier.append(pred_id)
        return predecessors

    def _ensure_assignment_row(
        self,
        *,
        project_id: str,
        scope_type: AssignmentScope,
        scope_key: str,
        voice_profile_id: str,
        priority: int,
        reason: str,
        assigned_by: str,
    ) -> str:
        existing = self.db.fetchone(
            """
            SELECT id FROM voice_assignment
            WHERE project_id = ?
              AND scope_type = ?
              AND scope_key = ?
              AND voice_profile_id = ?
              AND active = 1
            LIMIT 1
            """,
            (project_id, scope_type.value, scope_key, voice_profile_id),
        )
        if existing is not None:
            return str(existing["id"])

        asgn_id = f"vasgn-{uuid.uuid4().hex[:16]}"
        self.db.execute(
            """
            INSERT INTO voice_assignment (
                id, project_id, scope_type, scope_key, voice_profile_id,
                priority, active, reason, assigned_by, assigned_at
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            """,
            (
                asgn_id,
                project_id,
                scope_type.value,
                scope_key,
                voice_profile_id,
                priority,
                reason,
                assigned_by,
                utc_now_iso(),
            ),
        )
        return asgn_id

    def seed_archetype_profiles(
        self,
        project_id: str,
        catalog_path: Path | str | None = None,
        *,
        provider_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        auto_approve: bool = False,
        reviewed_by: str = "system",
    ) -> list[dict[str, Any]]:
        """Seed archetype voice profiles and archetype/race_sex_baseline/narrator assignments."""
        archetypes = load_archetypes_catalog(catalog_path)
        seeded_profiles: list[dict[str, Any]] = []
        by_race_sex: dict[tuple[str, str], list[tuple[VoiceArchetype, dict[str, Any]]]] = {}

        with self.db.transaction():
            for archetype in archetypes:
                existing = self.get_profile_by_slug(project_id, archetype.id)
                if existing is not None:
                    profile = existing
                    if (
                        auto_approve
                        and profile["status"] == ProfileStatus.DRAFT
                        and profile["version"] == 1
                        and profile["creation_method"] == CreationMethod.VOICE_DESIGN
                        and profile["archetype_id"] == archetype.id
                        and profile["design_instruction"] == archetype.design_prompt
                        and profile["rights_status"] == "original_design"
                        and profile["consent_notes"] == _DEFAULT_CATALOG_CONSENT_NOTE
                        and not profile["reference_audio_sha256"]
                        and not profile["reusable_prompt_sha256"]
                        and not profile["delivery_anchors"]
                    ):
                        profile = self.approve_profile(profile["id"], reviewed_by=reviewed_by)
                else:
                    desc = (
                        f"{archetype.display_name} ({archetype.race} {archetype.sex}, "
                        f"{archetype.age_band} {archetype.role}; {archetype.pitch} pitch, "
                        f"{archetype.texture} texture, {archetype.pace} pace, "
                        f"{archetype.accent_family})"
                    )
                    profile = self.create_profile(
                        project_id,
                        slug=archetype.id,
                        display_name=archetype.display_name,
                        description=desc,
                        archetype_id=archetype.id,
                        creation_method=CreationMethod.VOICE_DESIGN,
                        rights_status="original_design",
                        consent_notes=_DEFAULT_CATALOG_CONSENT_NOTE,
                        provider_id=provider_id,
                        model_revision=model_revision,
                        design_instruction=archetype.design_prompt,
                        supported_languages=("enUS",),
                        status=ProfileStatus.APPROVED if auto_approve else ProfileStatus.DRAFT,
                        reviewed_by=reviewed_by if auto_approve else None,
                    )

                seeded_profiles.append(profile)

                if archetype.role == "narrator" or (
                    archetype.race == "any" and archetype.sex == "neutral"
                ):
                    self._ensure_assignment_row(
                        project_id=project_id,
                        scope_type=AssignmentScope.NARRATOR,
                        scope_key="narrator",
                        voice_profile_id=profile["id"],
                        priority=archetype.priority,
                        reason=f"Seeded narrator archetype {archetype.id}",
                        assigned_by=reviewed_by,
                    )
                else:
                    scope_key = (
                        f"{archetype.race}:{archetype.sex}:{archetype.age_band}:{archetype.role}"
                    )
                    self._ensure_assignment_row(
                        project_id=project_id,
                        scope_type=AssignmentScope.ARCHETYPE,
                        scope_key=scope_key.lower(),
                        voice_profile_id=profile["id"],
                        priority=archetype.priority,
                        reason=f"Seeded archetype {archetype.id}",
                        assigned_by=reviewed_by,
                    )
                    if archetype.race != "any" and archetype.sex != "neutral":
                        by_race_sex.setdefault((archetype.race, archetype.sex), []).append(
                            (archetype, profile)
                        )

            # Seed deterministic race+sex baseline assignments from each (race, sex) group.
            chosen_baselines: dict[tuple[str, str], tuple[VoiceArchetype, dict[str, Any]]] = {}
            for (race, sex), entries in sorted(by_race_sex.items()):
                entries_sorted = sorted(
                    entries,
                    key=lambda item: (
                        0 if item[0].age_band == "adult" else 1,
                        item[0].priority,
                        item[0].id,
                    ),
                )
                best_arch, best_profile = entries_sorted[0]
                chosen_baselines[(race, sex)] = (best_arch, best_profile)
                self._ensure_assignment_row(
                    project_id=project_id,
                    scope_type=AssignmentScope.RACE_SEX_BASELINE,
                    scope_key=f"{race}:{sex}".lower(),
                    voice_profile_id=best_profile["id"],
                    priority=best_arch.priority,
                    reason=f"Seeded race+sex baseline from archetype {best_arch.id}",
                    assigned_by=reviewed_by,
                )

            # Also seed generic 'elf:{sex}' baselines when specific elven races are present.
            for sex in ("male", "female"):
                if ("elf", sex) in chosen_baselines:
                    continue
                for elven_race in ("high_elf", "night_elf", "blood_elf"):
                    if (elven_race, sex) in chosen_baselines:
                        elf_arch, elf_profile = chosen_baselines[(elven_race, sex)]
                        self._ensure_assignment_row(
                            project_id=project_id,
                            scope_type=AssignmentScope.RACE_SEX_BASELINE,
                            scope_key=f"elf:{sex}",
                            voice_profile_id=elf_profile["id"],
                            priority=elf_arch.priority,
                            reason=f"Seeded generic elf:{sex} baseline from {elf_arch.id}",
                            assigned_by=reviewed_by,
                        )
                        break

        return seeded_profiles
