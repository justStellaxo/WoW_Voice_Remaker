"""Paged conflict and coverage-gap lists for reviewers.

Every call reads each table a fixed number of times and returns one bounded page,
however many lines the corpus holds.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from wow_voice_remaker.corpus.reconciliation import ConflictRecord
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import ApprovalStatus, ContentType, GameFlavor, JobState
from wow_voice_remaker.voices.assignment import AssignmentResolver, voice_key
from wow_voice_remaker.voices.registry import voice_is_eligible

MAX_PAGE_SIZE = 500
GAP_KINDS: tuple[str, ...] = ("speaker", "voice", "script", "audio")
GAP_GROUPS: tuple[str, ...] = ("zone", "npc", "type", "source")
NO_ZONE = "-"  # Group key for speakers without a recorded zone
_BLOCKING_GAPS = frozenset(GAP_KINDS) - {"speaker"}
_CONFLICT_STATUSES = ("open", "resolved")


def _check_page(limit: int, offset: int) -> None:
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}")
    if type(offset) is not int or not 0 <= offset < 2**63:
        raise ValueError("offset must not be negative")


def _check_choice(name: str, value: str | None, choices: Iterable[str]) -> None:
    options = tuple(choices)
    if value is not None and value not in options:
        raise ValueError(f"{name} must be one of: {', '.join(options)}")


def _flavor(value: GameFlavor | str | None) -> str | None:
    return GameFlavor(value).value if value is not None else None


# ---------------------------------------------------------------------------
# Conflicts
# ---------------------------------------------------------------------------


def conflict_page(
    db: ProjectDatabase,
    project_id: str,
    *,
    status: str | None = "open",
    entity_kind: str | None = None,
    game_flavor: GameFlavor | str | None = None,
    locale: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Return one page of conflicts with the speaker and source names a reviewer needs."""
    _check_page(limit, offset)
    _check_choice("status", status, _CONFLICT_STATUSES)
    _check_choice("entity_kind", entity_kind, ("npc", "utterance"))
    # NPC keys read flavor:type:id|locale, line keys flavor|locale|type|source|flavor:type:id.
    clauses, params = ["c.project_id = ?"], [project_id]
    if status is not None:
        clauses.append("c.status = ?")
        params.append(status)
    if entity_kind is not None:
        clauses.append("c.entity_kind = ?")
        params.append(entity_kind)
    flavor = _flavor(game_flavor)
    if flavor is not None:
        clauses.append("substr(c.canonical_key, 1, ?) IN (?, ?)")
        params.extend([len(flavor) + 1, f"{flavor}:", f"{flavor}|"])
    if locale is not None:
        clauses.append(
            "substr(c.canonical_key, instr(c.canonical_key, '|') + 1, ?) || "
            "CASE c.entity_kind WHEN 'npc' THEN '|' ELSE '' END = ?"
        )
        params.extend([len(locale) + 1, f"{locale}|"])
    where = " AND ".join(clauses)
    total = db.fetchone(f"SELECT COUNT(*) FROM reconciliation_conflict c WHERE {where}", params)
    rows = db.fetchall(
        f"""
        SELECT c.*, ex.source_name AS existing_source_name,
               inc.source_name AS incoming_source_name
        FROM reconciliation_conflict c
        LEFT JOIN corpus_source ex ON ex.id = c.existing_source_id
        LEFT JOIN corpus_source inc ON inc.id = c.incoming_source_id
        WHERE {where}
        ORDER BY c.detected_at ASC, c.rowid ASC
        LIMIT ? OFFSET ?
        """,
        [*params, limit, offset],
    )
    items = []
    speakers: dict[tuple[str, str], str] = {}
    for row in rows:
        item = ConflictRecord.from_row(row).to_dict()
        item["existing_source_name"] = row["existing_source_name"]
        item["incoming_source_name"] = row["incoming_source_name"]
        first, _, rest = item["canonical_key"].partition("|")
        if item["entity_kind"] == "npc":
            speaker, language = first, rest
            item["content_type"] = item["source_identifier"] = None
        else:
            language, item["content_type"], tail = rest.split("|", 2)
            item["source_identifier"], speaker = tail.rsplit("|", 1)
        item["speaker_key"], item["locale"] = speaker, language
        speakers[speaker, language] = ""
        items.append(item)
    if speakers:
        found = db.fetchall(
            f"""
            SELECT game_flavor || ':' || entity_type || ':' || entity_id AS speaker_key,
                   locale, name
            FROM npc
            WHERE project_id = ? AND entity_id IN ({','.join('?' * len(speakers))})
            """,
            [project_id, *(int(key.rsplit(":", 1)[1]) for key, _ in speakers)],
        )
        speakers.update({(r["speaker_key"], r["locale"]): r["name"] for r in found})
    for item in items:
        item["npc_name"] = speakers[item["speaker_key"], item["locale"]] or None
    return {"total": int(total[0]), "limit": limit, "offset": offset, "conflicts": items}


# ---------------------------------------------------------------------------
# Coverage gaps
# ---------------------------------------------------------------------------


def _zones(raw: str | None) -> tuple[str, ...]:
    try:
        zones = json.loads(raw or "[]")
    except json.JSONDecodeError:
        zones = []
    names = {str(z) for z in zones} if isinstance(zones, list) else set()
    return tuple(sorted(names)) or (NO_ZONE,)


def _line_states(
    db: ProjectDatabase,
    project_id: str,
    *,
    game_flavor: GameFlavor | str | None,
    locale: str | None,
    preset_id: str | None,
) -> list[dict[str, Any]]:
    """Find what each line still lacks, using the export's own approval rules."""
    clauses, params = ["u.project_id = ?"], [project_id]
    flavor = _flavor(game_flavor)
    if flavor is not None:
        clauses.append("u.game_flavor = ?")
        params.append(flavor)
    if locale is not None:
        clauses.append("u.locale = ?")
        params.append(locale)
    scope = " AND ".join(clauses)
    lines = db.fetchall(
        f"""
        SELECT u.id, u.content_type, u.npc_id, u.speaker_key, u.effective_source_id AS source_id,
               u.effective_source_text AS source_text,
               n.name AS npc_name, n.zones_json
        FROM effective_utterance u LEFT JOIN npc n ON n.id = u.npc_id
        WHERE {scope}
        ORDER BY u.created_at, u.source_identifier, u.content_type, u.speaker_key, u.id
        """,
        params,
    )
    if not lines:
        return []

    approved = ApprovalStatus.APPROVED.value
    latest: dict[str, Any] = {}
    scripts: dict[str, Any] = {}
    for row in db.fetchall(
        f"""
        SELECT r.id, r.utterance_id, r.approval_status, r.dynamic_var_status,
               trim(r.spoken_text) = '' AS blank
        FROM current_utterance_revision r JOIN utterance u ON u.id = r.utterance_id
        WHERE {scope}
        ORDER BY r.revision_number DESC
        """,
        params,
    ):
        latest.setdefault(row["utterance_id"], row)
        if row["approval_status"] == approved:
            scripts.setdefault(row["utterance_id"], row)

    preset = "" if preset_id is None else "AND j.mastering_preset_id = ?"
    deliveries = {
        (row["utterance_revision_id"], row["voice_profile_id"])
        for row in db.fetchall(
            f"""
            SELECT DISTINCT j.utterance_revision_id, j.voice_profile_id
            FROM render_job j
            JOIN artifact a ON a.id = j.delivery_artifact_id AND a.project_id = j.project_id
            WHERE j.project_id = ? AND j.state IN (?, ?) AND a.kind = 'delivery'
              AND a.approval_status = ? {preset}
            """,
            [
                project_id, JobState.APPROVED.value, JobState.SUCCEEDED.value, approved,
                *([] if preset_id is None else [preset_id]),
            ],
        )
    }
    keys = {
        row["id"]: voice_key(row["npc_id"], row["speaker_key"], row["source_text"])
        for row in lines
    }
    voices = AssignmentResolver(db).resolve_speakers(project_id, set(keys.values()))

    states = []
    for row in lines:
        revision, script = latest.get(row["id"]), scripts.get(row["id"])
        excluded = any(
            r is not None and r["dynamic_var_status"] == "excluded_dynamic"
            for r in (revision, script)
        )
        profile = voices[keys[row["id"]]]
        missing = []
        if not excluded:
            has_voice = profile is not None and voice_is_eligible(profile)
            has_script = script is not None and not script["blank"]
            if row["npc_id"] is None:
                missing.append("speaker")
            if not has_voice:
                missing.append("voice")
            if not has_script:
                missing.append("script")
            if not (has_voice and has_script and (script["id"], profile["id"]) in deliveries):
                missing.append("audio")
        states.append({
            "id": row["id"], "content_type": row["content_type"],
            "speaker_key": row["speaker_key"], "npc_name": row["npc_name"],
            "zones": _zones(row["zones_json"]), "source_id": row["source_id"],
            "excluded": excluded, "missing": missing,
        })
    return states


def _select_lines(
    db: ProjectDatabase,
    project_id: str,
    *,
    game_flavor: GameFlavor | str | None,
    locale: str | None,
    preset_id: str | None,
    missing: str | None,
    zone: str | None,
    speaker_key: str | None,
    content_type: str | None,
    source_id: str | None,
) -> list[dict[str, Any]]:
    _check_choice("missing", missing, GAP_KINDS)
    _check_choice("content_type", content_type, (c.value for c in ContentType))
    return [
        line for line in _line_states(
            db, project_id, game_flavor=game_flavor, locale=locale, preset_id=preset_id
        )
        if (missing is None or missing in line["missing"])
        and (zone is None or zone in line["zones"])
        and (speaker_key is None or speaker_key == line["speaker_key"])
        and (content_type is None or content_type == line["content_type"])
        and (source_id is None or source_id == line["source_id"])
    ]


def _tally(lines: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total = excluded = ready = 0
    counts = dict.fromkeys(GAP_KINDS, 0)
    for line in lines:
        total += 1
        excluded += line["excluded"]
        ready += not line["excluded"] and _BLOCKING_GAPS.isdisjoint(line["missing"])
        for kind in line["missing"]:
            counts[kind] += 1
    return {"lines": total, "ready": ready, "excluded": excluded, "missing": counts}


def coverage_gaps(
    db: ProjectDatabase,
    project_id: str,
    *,
    group_by: str = "zone",
    game_flavor: GameFlavor | str | None = None,
    locale: str | None = None,
    preset_id: str | None = None,
    missing: str | None = None,
    zone: str | None = None,
    speaker_key: str | None = None,
    content_type: str | None = None,
    source_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Count missing speakers, voices, scripts and audio per zone, NPC, type or source.

    Lines of an NPC with several zones count in each of them. The totals count them once.
    """
    _check_page(limit, offset)
    _check_choice("group_by", group_by, GAP_GROUPS)
    lines = _select_lines(
        db, project_id, game_flavor=game_flavor, locale=locale, preset_id=preset_id,
        missing=missing, zone=zone, speaker_key=speaker_key, content_type=content_type,
        source_id=source_id,
    )
    labels = {NO_ZONE: "No zone recorded"} if group_by == "zone" else {}
    if group_by == "source":
        labels = {
            row["id"]: row["source_name"] for row in db.fetchall(
                "SELECT id, source_name FROM corpus_source WHERE project_id = ?", (project_id,)
            )
        }
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        if group_by == "zone":
            keys = line["zones"] if zone is None else (zone,)
        elif group_by == "npc":
            keys = (line["speaker_key"],)
            if line["npc_name"]:
                labels[line["speaker_key"]] = line["npc_name"]
        else:
            keys = (line["content_type" if group_by == "type" else "source_id"],)
        for key in keys:
            grouped.setdefault(key, []).append(line)
    groups = [
        {"key": key, "label": labels.get(key, key), **_tally(members)}
        for key, members in grouped.items()
    ]
    groups.sort(key=lambda g: (-g["missing"][missing or "audio"], g["label"].lower(), g["key"]))
    return {
        "group_by": group_by, "totals": _tally(lines), "group_count": len(groups),
        "limit": limit, "offset": offset, "groups": groups[offset:offset + limit],
    }


def gap_lines(
    db: ProjectDatabase,
    project_id: str,
    *,
    game_flavor: GameFlavor | str | None = None,
    locale: str | None = None,
    preset_id: str | None = None,
    missing: str | None = None,
    zone: str | None = None,
    speaker_key: str | None = None,
    content_type: str | None = None,
    source_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Return one page of the incomplete lines behind a coverage group."""
    _check_page(limit, offset)
    lines = [
        line for line in _select_lines(
            db, project_id, game_flavor=game_flavor, locale=locale, preset_id=preset_id,
            missing=missing, zone=zone, speaker_key=speaker_key, content_type=content_type,
            source_id=source_id,
        )
        if line["missing"]
    ]
    page = lines[offset:offset + limit]
    texts = {}
    if page:
        texts = {
            row["id"]: row for row in db.fetchall(
                f"""
                SELECT id, source_identifier, locale, effective_source_text
                FROM effective_utterance WHERE id IN ({','.join('?' * len(page))})
                """,
                [line["id"] for line in page],
            )
        }
    return {
        "total": len(lines), "limit": limit, "offset": offset,
        "lines": [
            {
                "utterance_id": line["id"], "content_type": line["content_type"],
                "speaker_key": line["speaker_key"], "npc_name": line["npc_name"],
                "zones": [z for z in line["zones"] if z != NO_ZONE],
                "source_id": line["source_id"], "missing": line["missing"],
                "source_identifier": texts[line["id"]]["source_identifier"],
                "locale": texts[line["id"]]["locale"],
                "source_text": texts[line["id"]]["effective_source_text"],
            }
            for line in page
        ],
    }


__all__ = [
    "GAP_GROUPS",
    "GAP_KINDS",
    "MAX_PAGE_SIZE",
    "NO_ZONE",
    "conflict_page",
    "coverage_gaps",
    "gap_lines",
]
