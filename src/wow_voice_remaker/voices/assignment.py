"""5-tier deterministic fallback voice assignment resolver."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    AssignmentScope,
    ProfileStatus,
    RemakerError,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.voices.registry import VoiceRegistry

_WILDCARDS: frozenset[str] = frozenset({"*", "any"})

_RACE_ALIASES: dict[str, str] = {
    "night elf": "night_elf",
    "night-elf": "night_elf",
    "nightelf": "night_elf",
    "high elf": "high_elf",
    "high-elf": "high_elf",
    "highelf": "high_elf",
    "blood elf": "blood_elf",
    "blood-elf": "blood_elf",
    "bloodelf": "blood_elf",
}

_SEX_ALIASES: dict[str, str] = {
    "m": "male",
    "man": "male",
    "male": "male",
    "f": "female",
    "woman": "female",
    "female": "female",
    "n": "neutral",
    "neutral": "neutral",
    "none": "",
    "unknown": "",
}


class AssignmentResolutionError(RemakerError, LookupError):
    """Raised when no voice assignment rule matches an NPC or speaker."""


@dataclass(frozen=True, slots=True)
class AssignmentResolution:
    """Explainable result of resolving an NPC or speaker through the 5-tier hierarchy."""

    npc_id: str
    speaker_key: str
    voice_profile_id: str
    winning_scope: AssignmentScope
    rule_id: str | None
    explanation: str
    needs_reassignment: bool = False
    original_profile_id: str | None = None
    lineage: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "npc_id": self.npc_id,
            "speaker_key": self.speaker_key,
            "voice_profile_id": self.voice_profile_id,
            "winning_scope": self.winning_scope.value,
            "rule_id": self.rule_id,
            "explanation": self.explanation,
            "needs_reassignment": self.needs_reassignment,
            "original_profile_id": self.original_profile_id,
            "lineage": list(self.lineage),
        }


def _normalize_token(raw: Any) -> str | None:
    if raw is None or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned if cleaned else None


def normalize_race(raw: Any) -> str | None:
    """Return one spelling per race so sources and assignment rules agree on it."""
    if raw is None or not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    if not low or low in {"unknown", "none"}:
        return None
    if low in _RACE_ALIASES:
        return _RACE_ALIASES[low]
    return _normalize_token(low)


def normalize_sex(raw: Any) -> str | None:
    """Return male, female or neutral for the abbreviations used by the sources."""
    if raw is None or not isinstance(raw, str):
        return None
    low = raw.strip().lower()
    if low in _SEX_ALIASES:
        mapped = _SEX_ALIASES[low]
        return mapped if mapped else None
    return _normalize_token(low)


def _normalize_scope_key(scope_type: AssignmentScope, scope_key: str) -> str:
    stripped = scope_key.strip()
    if not stripped:
        raise ValueError("scope_key must be non-empty")

    if scope_type == AssignmentScope.EXACT_NPC:
        return stripped.lower()
    if scope_type == AssignmentScope.NAMED_OVERRIDE:
        return stripped.lower()
    if scope_type == AssignmentScope.NARRATOR:
        return stripped.lower()
    if scope_type == AssignmentScope.RACE_SEX_BASELINE:
        parts = [p.strip().lower() for p in stripped.split(":")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"race_sex_baseline scope_key must be '{{race}}:{{sex}}', got {scope_key!r}"
            )
        race = normalize_race(parts[0]) or parts[0]
        sex = normalize_sex(parts[1]) or parts[1]
        return f"{race}:{sex}"
    if scope_type == AssignmentScope.ARCHETYPE:
        parts = [p.strip().lower() for p in stripped.split(":")]
        if len(parts) != 4 or not all(parts):
            raise ValueError(
                "archetype scope_key must be '{race}:{sex}:{age_band}:{role}' "
                f"(using '*' for wildcards), got {scope_key!r}"
            )
        normalizers = (normalize_race, normalize_sex, _normalize_token, _normalize_token)
        norm_parts = [
            "*" if part in _WILDCARDS else (normalize(part) or part)
            for part, normalize in zip(parts, normalizers, strict=True)
        ]
        return ":".join(norm_parts)
    return stripped.lower()


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _match_archetype_specificity(
    rule_scope_key: str,
    *,
    race: str | None,
    sex: str | None,
    age_band: str | None,
    role: str | None,
) -> int | None:
    """Return specificity rank (lower = more specific) if rule matches traits, else None.

    Ranks:
      0 -> exact `{race}:{sex}:{age_band}:{role}`
      1 -> partial `{race}:{sex}:*:{role}`
      2 -> partial `*:{sex}:{age_band}:{role}`
      3 -> partial `{race}:{sex}:{age_band}:*`
      4 -> partial `*:{sex}:*:{role}`
    """
    parts = [p.strip().lower() for p in rule_scope_key.split(":")]
    if len(parts) != 4:
        return None
    r_race, r_sex, r_age, r_role = parts

    race_wild = r_race in _WILDCARDS
    sex_wild = r_sex in _WILDCARDS
    age_wild = r_age in _WILDCARDS
    role_wild = r_role in _WILDCARDS

    # Sex must match concretely (wildcards on sex are not allowed for archetype matching
    # unless explicitly '*' and role matches).
    if not sex_wild:
        if sex is None or r_sex != sex:
            return None
    if not race_wild:
        if race is None or r_race != race:
            return None
    if not age_wild:
        if age_band is None or r_age != age_band:
            return None
    if not role_wild:
        if role is None or r_role != role:
            return None

    # Exact 4-field match
    if not (race_wild or sex_wild or age_wild or role_wild):
        return 0
    # {race}:{sex}:*:{role}
    if not race_wild and not sex_wild and age_wild and not role_wild:
        return 1
    # *:{sex}:{age_band}:{role}
    if race_wild and not sex_wild and not age_wild and not role_wild:
        return 2
    # {race}:{sex}:{age_band}:*
    if not race_wild and not sex_wild and not age_wild and role_wild:
        return 3
    # *:{sex}:*:{role}
    if race_wild and not sex_wild and age_wild and not role_wild:
        return 4
    return None


class AssignmentResolver:
    """Deterministic 5-tier fallback resolver for NPC and utterance voice assignment."""

    def __init__(self, db: ProjectDatabase) -> None:
        self.db = db
        self.registry = VoiceRegistry(db)
        self._batch_project: str | None = None
        self._npcs: dict[str, dict[str, Any]] = {}
        self._rules: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
        self._lineages: dict[str, tuple[dict[str, Any], list[str]]] = {}

    def for_batch(self, project_id: str) -> AssignmentResolver:
        """Return a short-lived reader for one pass. Never cache across workspace edits."""
        reader = AssignmentResolver(self.db)
        reader._batch_project = project_id
        for rule in self.list_assignments(project_id):
            scope = str(rule["scope_type"])
            key = str(rule["scope_key"]).lower()
            reader._rules.setdefault((scope, key), []).append(rule)
            reader._rules.setdefault((scope, None), []).append(rule)
        rows = self.db.fetchall(
            """
            SELECT id, game_flavor, entity_type, entity_id, name, race, sex,
                   factual_meta_json, inferred_brief_json
            FROM npc WHERE project_id = ?
            ORDER BY game_flavor, entity_type, entity_id, locale, id
            """,
            (project_id,),
        )
        reader._npcs = {str(row["id"]): dict(row) for row in rows}
        return reader

    def add_assignment(
        self,
        project_id: str,
        scope_type: AssignmentScope | str,
        scope_key: str,
        voice_profile_id: str,
        *,
        priority: int = 100,
        reason: str = "",
        assigned_by: str = "system",
        assignment_id: str | None = None,
    ) -> str:
        """Create an active voice assignment rule and return its rule ID."""
        scope = (
            scope_type
            if isinstance(scope_type, AssignmentScope)
            else AssignmentScope(scope_type)
        )
        normalized_key = _normalize_scope_key(scope, scope_key)

        profile = self.registry.require_profile(voice_profile_id)
        if profile["project_id"] != project_id:
            raise ValueError(
                f"Voice profile {voice_profile_id!r} does not belong to project {project_id!r}"
            )

        rule_id = assignment_id.strip() if assignment_id else f"vasgn-{uuid.uuid4().hex[:16]}"
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO voice_assignment (
                    id, project_id, scope_type, scope_key, voice_profile_id,
                    priority, active, reason, assigned_by, assigned_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    rule_id,
                    project_id,
                    scope.value,
                    normalized_key,
                    voice_profile_id,
                    int(priority),
                    reason.strip(),
                    assigned_by.strip() or "system",
                    utc_now_iso(),
                ),
            )
        return rule_id

    def deactivate_assignment(self, assignment_id: str) -> None:
        """Mark an existing assignment rule inactive."""
        with self.db.transaction():
            cur = self.db.execute(
                "UPDATE voice_assignment SET active = 0 WHERE id = ?",
                (assignment_id,),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Voice assignment not found: {assignment_id!r}")

    def list_assignments(
        self,
        project_id: str,
        *,
        active_only: bool = True,
        scope_type: AssignmentScope | str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]
        if active_only:
            clauses.append("active = 1")
        if scope_type is not None:
            scope = (
                scope_type
                if isinstance(scope_type, AssignmentScope)
                else AssignmentScope(scope_type)
            )
            clauses.append("scope_type = ?")
            params.append(scope.value)

        rows = self.db.fetchall(
            "SELECT * FROM voice_assignment WHERE "
            + " AND ".join(clauses)
            + " ORDER BY priority ASC, id ASC",
            params,
        )
        return [dict(r) for r in rows]

    def _pick_deterministic_winner(
        self,
        candidates: list[dict[str, Any]],
        *,
        speaker_key: str,
    ) -> dict[str, Any]:
        return min(
            candidates,
            key=lambda row: (
                int(row["priority"]),
                sha256_text(f"{speaker_key}:{row['id']}"),
            ),
        )

    def _build_resolution(
        self,
        *,
        npc_id: str,
        speaker_key: str,
        winning_scope: AssignmentScope,
        rule: dict[str, Any],
        match_detail: str,
    ) -> AssignmentResolution:
        original_profile_id = str(rule["voice_profile_id"])
        cached = self._lineages.get(original_profile_id)
        if cached is None:
            cached = self.registry.trace_replacement_lineage(original_profile_id)
            if self._batch_project is not None:
                self._lineages[original_profile_id] = cached
        terminal_profile, lineage = cached
        resolved_profile_id = str(terminal_profile["id"])

        explanation_parts = [
            f"tier={winning_scope.value}",
            f"rule={rule['id']}",
            f"scope_key={rule['scope_key']!r}",
            f"priority={rule['priority']}",
            match_detail,
        ]

        needs_reassignment = False
        if len(lineage) > 1:
            explanation_parts.append(
                f"followed retired profile lineage: {' -> '.join(lineage)}"
            )

        if terminal_profile["status"] == ProfileStatus.RETIRED.value:
            needs_reassignment = True
            explanation_parts.append(
                f"WARNING: profile {resolved_profile_id!r} is retired with no replacement "
                "(requires reassignment)"
            )

        return AssignmentResolution(
            npc_id=npc_id,
            speaker_key=speaker_key,
            voice_profile_id=resolved_profile_id,
            winning_scope=winning_scope,
            rule_id=str(rule["id"]),
            explanation="; ".join(explanation_parts),
            needs_reassignment=needs_reassignment,
            original_profile_id=original_profile_id,
            lineage=tuple(lineage),
        )

    def _fetch_active_rules_by_scope(
        self,
        project_id: str,
        scope: AssignmentScope,
        scope_key: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._batch_project == project_id:
            key = scope_key.lower() if scope_key is not None else None
            return self._rules.get((scope.value, key), [])
        if scope_key is not None:
            rows = self.db.fetchall(
                """
                SELECT * FROM voice_assignment
                WHERE project_id = ?
                  AND scope_type = ?
                  AND LOWER(scope_key) = ?
                  AND active = 1
                """,
                (project_id, scope.value, scope_key.lower()),
            )
        else:
            rows = self.db.fetchall(
                """
                SELECT * FROM voice_assignment
                WHERE project_id = ?
                  AND scope_type = ?
                  AND active = 1
                """,
                (project_id, scope.value),
            )
        return [dict(r) for r in rows]

    def resolve_npc(self, project_id: str, npc_id: str) -> AssignmentResolution:
        """Resolve an NPC strictly through the 5-tier deterministic fallback hierarchy."""
        if self._batch_project == project_id:
            npc_row = self._npcs.get(npc_id)
        else:
            npc_row = self.db.fetchone(
                "SELECT * FROM npc WHERE project_id = ? AND id = ?",
                (project_id, npc_id),
            )
        if npc_row is None:
            raise KeyError(f"NPC {npc_id!r} not found in project {project_id!r}")
        npc = dict(npc_row)

        speaker_key = (
            f"{str(npc['game_flavor']).strip().lower()}:"
            f"{str(npc['entity_type']).strip().lower()}:"
            f"{int(npc['entity_id'])}"
        )

        # Tier 1: exact_npc
        exact_rules = self._fetch_active_rules_by_scope(
            project_id, AssignmentScope.EXACT_NPC, speaker_key
        )
        if exact_rules:
            winner = self._pick_deterministic_winner(exact_rules, speaker_key=speaker_key)
            return self._build_resolution(
                npc_id=npc_id,
                speaker_key=speaker_key,
                winning_scope=AssignmentScope.EXACT_NPC,
                rule=winner,
                match_detail=f"matched exact speaker_key {speaker_key!r}",
            )

        # Tier 2: named_override
        npc_name_key = str(npc["name"]).strip().lower()
        if npc_name_key:
            named_rules = self._fetch_active_rules_by_scope(
                project_id, AssignmentScope.NAMED_OVERRIDE, npc_name_key
            )
            if named_rules:
                winner = self._pick_deterministic_winner(named_rules, speaker_key=speaker_key)
                return self._build_resolution(
                    npc_id=npc_id,
                    speaker_key=speaker_key,
                    winning_scope=AssignmentScope.NAMED_OVERRIDE,
                    rule=winner,
                    match_detail=f"matched named_override for {npc['name']!r}",
                )

        # Extract factual traits + inferred casting brief traits
        factual_meta = _parse_json_dict(npc.get("factual_meta_json"))
        inferred_brief = _parse_json_dict(npc.get("inferred_brief_json"))

        race = normalize_race(npc.get("race"))
        sex = normalize_sex(npc.get("sex"))
        age_band = _normalize_token(factual_meta.get("age_band")) or _normalize_token(
            inferred_brief.get("age_band")
        )
        role = _normalize_token(factual_meta.get("role")) or _normalize_token(
            inferred_brief.get("role")
        )

        # Tier 3: archetype ({race}:{sex}:{age_band}:{role} + partial wildcards)
        archetype_rules = self._fetch_active_rules_by_scope(
            project_id, AssignmentScope.ARCHETYPE
        )
        # Legacy imports may carry a catalog ID instead of a four-part trait key.
        hint = _normalize_token(factual_meta.get("archetype_hint")) or _normalize_token(
            inferred_brief.get("archetype_id")
        )
        if archetype_rules and (race or sex or age_band or role or hint):
            best_rank: int | None = None
            ranked_matches: list[dict[str, Any]] = []
            for rule in archetype_rules:
                rank = _match_archetype_specificity(
                    str(rule["scope_key"]),
                    race=race,
                    sex=sex,
                    age_band=age_band,
                    role=role,
                )
                if rank is None and hint and hint == str(rule["scope_key"]).strip().lower():
                    rank = 0
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    ranked_matches = [rule]
                elif rank == best_rank:
                    ranked_matches.append(rule)

            if ranked_matches:
                winner = self._pick_deterministic_winner(ranked_matches, speaker_key=speaker_key)
                match_kind = (
                    "exact archetype"
                    if best_rank == 0
                    else f"partial archetype (rank={best_rank})"
                )
                return self._build_resolution(
                    npc_id=npc_id,
                    speaker_key=speaker_key,
                    winning_scope=AssignmentScope.ARCHETYPE,
                    rule=winner,
                    match_detail=(
                        f"matched {match_kind} for traits "
                        f"(race={race}, sex={sex}, age_band={age_band}, role={role})"
                    ),
                )

        # Tier 4: race_sex_baseline ({race}:{sex})
        if race and sex:
            baseline_key = f"{race}:{sex}"
            baseline_rules = self._fetch_active_rules_by_scope(
                project_id, AssignmentScope.RACE_SEX_BASELINE, baseline_key
            )
            if baseline_rules:
                winner = self._pick_deterministic_winner(baseline_rules, speaker_key=speaker_key)
                return self._build_resolution(
                    npc_id=npc_id,
                    speaker_key=speaker_key,
                    winning_scope=AssignmentScope.RACE_SEX_BASELINE,
                    rule=winner,
                    match_detail=f"fell back to race_sex_baseline {baseline_key!r}",
                )

        # Tier 5: narrator
        narrator_rules = self._fetch_active_rules_by_scope(
            project_id, AssignmentScope.NARRATOR, "narrator"
        )
        if not narrator_rules:
            narrator_rules = self._fetch_active_rules_by_scope(
                project_id, AssignmentScope.NARRATOR
            )
        if narrator_rules:
            winner = self._pick_deterministic_winner(narrator_rules, speaker_key=speaker_key)
            return self._build_resolution(
                npc_id=npc_id,
                speaker_key=speaker_key,
                winning_scope=AssignmentScope.NARRATOR,
                rule=winner,
                match_detail=(
                    f"fell back to narrator (race={race}, sex={sex}, "
                    f"age_band={age_band}, role={role})"
                ),
            )

        raise AssignmentResolutionError(
            "No active voice assignment rule (including narrator fallback) matched NPC "
            f"{npc_id!r} ({speaker_key!r}) in project {project_id!r}"
        )

    def resolve_speaker_key_only(
        self,
        project_id: str,
        speaker_key: str,
        *,
        npc_id: str = "",
    ) -> AssignmentResolution:
        """Resolve an utterance without an NPC row via exact_npc -> narrator fallback."""
        norm_key = speaker_key.strip().lower()
        exact_rules = self._fetch_active_rules_by_scope(
            project_id, AssignmentScope.EXACT_NPC, norm_key
        )
        if exact_rules:
            winner = self._pick_deterministic_winner(exact_rules, speaker_key=norm_key)
            return self._build_resolution(
                npc_id=npc_id,
                speaker_key=norm_key,
                winning_scope=AssignmentScope.EXACT_NPC,
                rule=winner,
                match_detail=f"matched exact speaker_key {norm_key!r} (no NPC metadata row)",
            )

        narrator_rules = self._fetch_active_rules_by_scope(
            project_id, AssignmentScope.NARRATOR, "narrator"
        )
        if not narrator_rules:
            narrator_rules = self._fetch_active_rules_by_scope(
                project_id, AssignmentScope.NARRATOR
            )
        if narrator_rules:
            winner = self._pick_deterministic_winner(narrator_rules, speaker_key=norm_key)
            return self._build_resolution(
                npc_id=npc_id,
                speaker_key=norm_key,
                winning_scope=AssignmentScope.NARRATOR,
                rule=winner,
                match_detail="fell back to narrator (utterance has no NPC metadata row)",
            )

        raise AssignmentResolutionError(
            f"No active voice assignment rule matched speaker_key {speaker_key!r} "
            f"in project {project_id!r}"
        )

    def resolve_utterance(self, project_id: str, utterance_id: str) -> AssignmentResolution:
        """Resolve the effective voice profile for a single utterance."""
        row = self.db.fetchone(
            "SELECT id, npc_id, speaker_key FROM utterance WHERE project_id = ? AND id = ?",
            (project_id, utterance_id),
        )
        if row is None:
            raise KeyError(f"Utterance {utterance_id!r} not found in project {project_id!r}")
        if row["npc_id"] is not None:
            return self.resolve_npc(project_id, str(row["npc_id"]))
        return self.resolve_speaker_key_only(project_id, str(row["speaker_key"]))

    def resolve_speakers(
        self, project_id: str, speakers: Iterable[tuple[str | None, str]]
    ) -> dict[tuple[str | None, str], dict[str, Any] | None]:
        """Map each `(npc_id, speaker_key)` to its usable voice profile in one pass."""
        reader = self.for_batch(project_id)
        profiles: dict[tuple[str | None, str], dict[str, Any] | None] = {}
        for npc_id, speaker_key in speakers:
            try:
                resolution = (
                    reader.resolve_npc(project_id, npc_id)
                    if npc_id is not None
                    else reader.resolve_speaker_key_only(project_id, speaker_key)
                )
            except AssignmentResolutionError:
                profiles[npc_id, speaker_key] = None
                continue
            terminal, _ = reader._lineages[str(resolution.original_profile_id)]
            profiles[npc_id, speaker_key] = None if resolution.needs_reassignment else terminal
        return profiles

    def resolve_all_npcs(self, project_id: str) -> list[AssignmentResolution]:
        """Resolve every NPC in a project in deterministic speaker order."""
        reader = self.for_batch(project_id)
        return [reader.resolve_npc(project_id, npc_id) for npc_id in reader._npcs]
