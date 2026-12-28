"""Reuse reviewed lines of one game version for the same lines of another one.

Both versions live in one project. A line counts as the same if its event, speaker and quest
match and the game shows the same words. Everything else is only reported.
"""

from __future__ import annotations

import re
import uuid
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from wow_voice_remaker.audio.presets import MasteringPreset, get_preset
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    DeliveryPlan,
    GameFlavor,
    JobState,
    QCStatus,
    SpeakerKey,
    canonical_json,
    strict_json_object,
    utc_now_iso,
)
from wow_voice_remaker.export.player import match_text
from wow_voice_remaker.queue.cache_key import normalize_generation_params, revision_cache_key
from wow_voice_remaker.voices.assignment import AssignmentResolutionError, AssignmentResolver
from wow_voice_remaker.voices.registry import VoiceRegistry, voice_is_eligible

_QUEST_EVENTS = {"accept", "progress", "complete"}
_NPC_FACTS = ("subname", "race", "sex", "faction", "rank")
_BY_SEX = re.compile(r"\$[gG]\s*([^:;]*):([^;]*);")
_REVISION_COPY = (
    "spoken_text", "spoken_text_sha256", "ruleset_version", "llm_model_id", "delivery_plan_json",
    "transformation_log_json", "dynamic_var_status", "confidence", "approval_status",
    "reviewed_by", "reviewed_at",
)
_UNDECIDED = {ApprovalStatus.DRAFT.value, ApprovalStatus.NEEDS_REVIEW.value}
_LABELS = {"preset_id", "version", "display_name", "target_flavor", "notes"}


def _wordings(text: str) -> set[str]:
    """Return the text as it can appear in a capture, where the game has chosen $g wording."""
    words = re.sub(r"\$[ncr](?![a-z])", lambda m: m[0].upper(), match_text(text))
    return {words, *(" ".join(_BY_SEX.sub(rf"\{sex}", words).split()) for sex in (1, 2))}


def _same_sound(first: MasteringPreset, second: MasteringPreset) -> bool:
    """Whether two presets encode the same master into the same delivery file."""
    return all(
        getattr(first, f.name) == getattr(second, f.name)
        for f in fields(MasteringPreset) if f.name not in _LABELS
    )


def _lines(db: ProjectDatabase, project_id: str, flavor: GameFlavor, locale: str) -> list[dict]:
    rows = db.fetchall(
        """
        SELECT id, content_type, source_identifier, speaker_key, npc_id, selected_conflict_id,
               effective_source_text AS text
        FROM effective_utterance
        WHERE project_id = ? AND game_flavor = ? AND locale = ?
        ORDER BY content_type, source_identifier, speaker_key, id
        """,
        (project_id, flavor.value, locale),
    )
    result = []
    for row in rows:
        speaker = SpeakerKey.from_string(str(row["speaker_key"]))
        place = (str(row["content_type"]), speaker.entity_type, speaker.entity_id)
        if row["content_type"] in _QUEST_EVENTS:
            place += (str(row["source_identifier"]),)
        result.append({**dict(row), "place": place})
    return result


def _match(sources: list[dict], targets: list[dict]) -> tuple[list[tuple[dict, dict]], list, int]:
    """Pair identical lines, and list texts that changed at the same quest event."""
    by_place: dict[tuple, list[dict]] = defaultdict(list)
    for line in sources:
        by_place[line["place"]].append(line)
    same, changed, new = [], [], 0
    for target in targets:
        candidates = by_place.get(target["place"], ())
        words = _wordings(target["text"])
        source = next((c for c in candidates if _wordings(c["text"]) & words), None)
        if source is not None:
            same.append((source, target))
        elif candidates and target["content_type"] in _QUEST_EVENTS:
            changed.append((candidates[0], target))
        else:
            new += 1
    return same, changed, new


def _latest_revision(db: ProjectDatabase, utterance_id: str) -> dict[str, Any] | None:
    row = db.fetchone(
        "SELECT * FROM current_utterance_revision WHERE utterance_id = ? "
        "ORDER BY revision_number DESC LIMIT 1",
        (utterance_id,),
    )
    return dict(row) if row is not None else None


def _carry_npc_facts(db: ProjectDatabase, source_id: str, target_id: str, apply: bool) -> bool:
    """Fill empty facts of a speaker from the same speaker in the other game version."""
    source, target = (
        dict(db.fetchone("SELECT * FROM npc WHERE id = ?", (i,)) or {})
        for i in (source_id, target_id)
    )
    if not source or not target or source["name"].casefold() != target["name"].casefold():
        return False
    missing = {f: source[f] for f in _NPC_FACTS if source[f] and not target[f]}
    if missing and apply:
        meta = strict_json_object(target["factual_meta_json"] or "{}")
        meta["field_sources"] = {
            **(meta.get("field_sources") or {}), **dict.fromkeys(missing, source["source_id"]),
        }
        assignments = ", ".join(f"{name} = ?" for name in missing)
        db.execute(
            f"UPDATE npc SET {assignments}, factual_meta_json = ? WHERE id = ?",
            (*missing.values(), canonical_json(meta), target_id),
        )
    return bool(missing)


def _carry_revision(
    db: ProjectDatabase, revision: Mapping[str, Any], target: Mapping[str, Any],
    source: Mapping[str, Any], flavor: GameFlavor,
) -> dict[str, Any]:
    evidence = strict_json_object(revision["evidence_json"] or "{}")
    evidence["carried_from"] = {
        "game_flavor": flavor.value, "utterance_id": source["id"], "revision_id": revision["id"],
    }
    row = {
        "id": f"rev-{uuid.uuid4().hex[:16]}",
        "utterance_id": target["id"],
        "revision_number": db.next_revision_number(
            target["id"], target["selected_conflict_id"]
        ),
        **{name: revision[name] for name in _REVISION_COPY},
        "evidence_json": canonical_json(evidence),
        "created_at": utc_now_iso(),
        "source_conflict_id": target["selected_conflict_id"],
    }
    _insert(db, "utterance_revision", row)
    return row


def _insert(db: ProjectDatabase, table: str, row: Mapping[str, Any]) -> None:
    db.execute(
        f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
        tuple(row.values()),
    )


def _copy_delivery(db: ProjectDatabase, artifact_id: str) -> str:
    """Give the other game version its own approval record for the same stored file."""
    row = dict(db.fetchone("SELECT * FROM artifact WHERE id = ?", (artifact_id,)))
    row["id"] = f"art-{uuid.uuid4().hex[:16]}"
    _insert(db, "artifact", row)
    for check in db.fetchall("SELECT * FROM qc_result WHERE artifact_id = ?", (artifact_id,)):
        _insert(db, "qc_result", {
            **dict(check), "id": f"qc-{uuid.uuid4().hex[:16]}", "artifact_id": row["id"],
        })
    return row["id"]


def _approved_job(db: ProjectDatabase, project_id: str, revision_id: str) -> dict | None:
    row = db.fetchone(
        """
        SELECT rj.* FROM render_job rj
        JOIN artifact a ON a.id = rj.delivery_artifact_id AND a.project_id = rj.project_id
        JOIN artifact m ON m.id = rj.master_artifact_id AND m.project_id = rj.project_id
        WHERE rj.project_id = ? AND rj.utterance_revision_id = ?
          AND rj.state IN (?, ?) AND a.kind = 'delivery' AND a.approval_status = ?
          AND a.qc_status IN (?, ?) AND m.approval_status != ?
        ORDER BY rj.updated_at DESC, rj.id DESC LIMIT 1
        """,
        (
            project_id, revision_id, JobState.APPROVED.value, JobState.SUCCEEDED.value,
            ApprovalStatus.APPROVED.value, QCStatus.PASSED.value, QCStatus.WARNING.value,
            ApprovalStatus.REJECTED.value,
        ),
    )
    return dict(row) if row is not None else None


def carry_over(
    db: ProjectDatabase,
    project_id: str,
    *,
    source_flavor: GameFlavor,
    target_flavor: GameFlavor,
    locale: str,
    target_preset: MasteringPreset,
    apply: bool = False,
) -> dict[str, Any]:
    """Compare two game versions and, with `apply`, reuse scripts, approvals and audio.

    Existing work on the target line is never replaced. Audio is reused only if the target
    speaker has the same approved voice, so run this again after assigning voices.
    """
    if source_flavor is target_flavor:
        raise ValueError("Choose two different game versions")
    sources = _lines(db, project_id, source_flavor, locale)
    targets = _lines(db, project_id, target_flavor, locale)
    same, changed, new = _match(sources, targets)
    counts = dict.fromkeys((
        "npc_facts", "scripts", "audio", "audio_to_master", "audio_other_voice", "kept",
        "source_not_approved",
    ), 0)

    with db.transaction():
        for source_npc, target_npc in sorted({
            (s["npc_id"], t["npc_id"]) for s, t in same if s["npc_id"] and t["npc_id"]
        }):
            counts["npc_facts"] += _carry_npc_facts(db, source_npc, target_npc, apply)

        resolver = AssignmentResolver(db).for_batch(project_id) if targets else None
        registry = VoiceRegistry(db)
        for source, target in same:
            revision = _latest_revision(db, source["id"])
            if (
                revision is None
                or revision["approval_status"] != ApprovalStatus.APPROVED.value
                or revision["dynamic_var_status"] == "excluded_dynamic"
            ):
                counts["source_not_approved"] += 1
                continue
            current = _latest_revision(db, target["id"])
            undecided = current is None or current["approval_status"] in _UNDECIDED
            if not undecided and any(
                current[name] != revision[name]
                for name in ("approval_status", "spoken_text_sha256", "delivery_plan_json")
            ):
                counts["kept"] += 1  # Someone already decided on this line.
                continue
            if undecided:
                counts["scripts"] += 1
                if apply:
                    current = _carry_revision(db, revision, target, source, source_flavor)

            job = _approved_job(db, project_id, revision["id"])
            if job is None:
                continue
            has_job = current is not None and db.fetchone(
                "SELECT 1 FROM render_job WHERE project_id = ? AND utterance_revision_id = ? "
                "AND master_artifact_id IS NOT NULL AND state IN (?, ?)",
                (project_id, current["id"], JobState.APPROVED.value, JobState.SUCCEEDED.value),
            )
            if has_job:
                continue
            try:
                voice_id = (
                    resolver.resolve_npc(project_id, target["npc_id"]) if target["npc_id"]
                    else resolver.resolve_speaker_key_only(project_id, target["speaker_key"])
                ).voice_profile_id
            except AssignmentResolutionError:
                voice_id = None
            profile = registry.get_profile(voice_id) if voice_id else None
            if voice_id != job["voice_profile_id"] or not profile or not voice_is_eligible(profile):
                counts["audio_other_voice"] += 1
                continue
            reuse_file = _same_sound(get_preset(job["mastering_preset_id"]), target_preset)
            counts["audio" if reuse_file else "audio_to_master"] += 1
            if not apply:
                continue
            now = utc_now_iso()
            _insert(db, "render_job", {
                **job,
                "id": f"rjob-{uuid.uuid4().hex[:16]}",
                "utterance_revision_id": current["id"],
                "mastering_preset_id": target_preset.preset_id,
                "cache_key": revision_cache_key(
                    game_flavor=target_flavor.value, locale=locale,
                    spoken_text_sha256=current["spoken_text_sha256"],
                    delivery=DeliveryPlan.from_dict(
                        strict_json_object(current["delivery_plan_json"])
                    ),
                    profile_hash=profile["profile_revision_hash"],
                    provider_id=job["provider_id"], model_revision=job["model_revision"],
                    generation_params=normalize_generation_params(
                        strict_json_object(job["generation_params_json"])
                    ),
                    preset_hash=target_preset.preset_hash,
                ),
                "state": job["state"] if reuse_file else JobState.SUCCEEDED.value,
                "delivery_artifact_id": (
                    _copy_delivery(db, job["delivery_artifact_id"]) if reuse_file else None
                ),
                "created_at": now,
                "updated_at": now,
            })

    return {
        "source_flavor": source_flavor.value,
        "target_flavor": target_flavor.value,
        "locale": locale,
        "applied": apply,
        "source_lines": len(sources),
        "target_lines": len(targets),
        "identical": len(same),
        "new": new,
        "changed": [
            {
                "content_type": target["content_type"],
                "source_identifier": target["source_identifier"],
                "speaker_key": target["speaker_key"],
                "utterance_id": target["id"],
                "source_text": source["text"],
                "target_text": target["text"],
            }
            for source, target in changed
        ],
        "carried": counts,
    }


__all__ = ["carry_over"]
