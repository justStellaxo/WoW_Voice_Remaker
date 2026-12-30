"""Bring the speech culture catalog into a project: voices, rules, updates and an overview."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from wow_voice_remaker.config import default_recipes_dir
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import AccentStatus, AssignmentScope, CreationMethod, ProfileStatus
from wow_voice_remaker.voices.accents import (
    ACCENT_SOURCES,
    AccentChecks,
    AccentSupport,
    accent_support,
    write_json_atomically,
)
from wow_voice_remaker.voices.assignment import (
    AssignmentResolutionError,
    AssignmentResolver,
    culture_rule_id,
    identify_culture,
    npc_places,
)
from wow_voice_remaker.voices.cultures import (
    ANY,
    CATALOG_FILE,
    CultureCatalog,
    SpeechCulture,
    StarterVoice,
    load_catalog,
    load_project_catalog,
    parse_catalog,
    project_catalog_path,
    read_catalog_json,
    with_way_of_speaking,
)
from wow_voice_remaker.voices.invalidation import InvalidationPlanner
from wow_voice_remaker.voices.registry import VoiceRegistry, voice_is_eligible

_CONSENT_NOTE = (
    "Original voice design from recipes/speech_cultures.json; "
    "no real actor imitation or copyrighted character likeness."
)
_RULE_REASON = "Speech culture catalog"
_REMOVED_REASON = "No longer in the speech culture catalog"
_SAMPLE_SIZE = 25


class _PreviewDone(Exception):
    """Leaves the transaction of a preview so that nothing is kept."""


def _owned(profile: Mapping[str, Any], *designs: str) -> bool:
    """True while a voice is still exactly what the catalog made, apart from auditions."""
    return (
        profile["creation_method"] == CreationMethod.VOICE_DESIGN
        and profile["design_instruction"] in designs
    )


def _has_recording(profile: Mapping[str, Any] | None) -> bool:
    return profile is not None and bool(
        profile["reference_audio_sha256"] or profile["reusable_prompt_sha256"]
    )


class CultureCasting:
    """Seeds and updates culture voices and reports who speaks how."""

    def __init__(
        self, db: ProjectDatabase, project_id: str, *, shipped_catalog: Path | None = None
    ) -> None:
        self.db = db
        self.project_id = project_id
        self.registry = VoiceRegistry(db)
        self.accent_checks = AccentChecks(db.db_path)
        self._own_path = project_catalog_path(db.db_path)
        self._shipped_path = shipped_catalog or default_recipes_dir() / CATALOG_FILE

    # ------------------------------------------------------------------ catalog

    def _current_payload(self) -> dict[str, Any]:
        path = self._own_path if self._own_path.is_file() else self._shipped_path
        return read_catalog_json(path)

    def catalog(self) -> CultureCatalog:
        """The catalog that decides the casting of this project."""
        if self._own_path.is_file():
            return load_project_catalog(self.db.db_path)
        return parse_catalog(self._current_payload())

    def _engine_facts(self) -> dict[str, Any]:
        """Knowledge about engines comes with the studio, not with the project's casting."""
        return dict(load_catalog(self._shipped_path).engines)

    def _newer_catalog(self) -> bool:
        if not self._own_path.is_file():
            return False
        own, shipped = (
            {key: value for key, value in read_catalog_json(path).items()
             if key != "accent_engines"}
            for path in (self._own_path, self._shipped_path)
        )
        return own != shipped

    # ------------------------------------------------------------------ changes

    def seed(
        self,
        *,
        catalog_path: Path | str | None = None,
        use_shipped: bool = False,
        cultures: Collection[str] | None = None,
        used_only: bool = False,
        provider_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        reviewed_by: str = "system",
        preview: bool = False,
    ) -> dict[str, Any]:
        """Create missing culture voices and rules, and update the ones already there.

        New versions are always drafts, because nobody has heard whether the accent works.
        Untouched voices with the old form of description move to the new one.
        The project keeps its own catalog copy. `use_shipped` or `catalog_path` replaces it.
        `cultures` and `used_only` limit which cultures receive new voices.
        """
        if catalog_path is not None:
            payload = read_catalog_json(Path(catalog_path).expanduser())
        elif use_shipped:
            payload = read_catalog_json(self._shipped_path)
        else:
            payload = self._current_payload()
        catalog = parse_catalog(payload)
        wanted = set(catalog.cultures)
        if cultures is not None:
            unknown = sorted(set(cultures) - wanted)
            if unknown:
                raise KeyError(f"Unknown speech culture: {', '.join(unknown)}")
            wanted = set(cultures)
        if used_only:
            wanted &= {
                match.culture_id
                for match in (identify_culture(catalog, npc) for npc in self._npcs())
                if match.culture_id is not None
            }
        return self._apply(
            payload, catalog, wanted, preview=preview, provider_id=provider_id,
            model_revision=model_revision, reviewed_by=reviewed_by,
        )

    def set_way_of_speaking(
        self, culture_id: str, *, accent: str | None = None, rhythm: str | None = None,
        source: str | None = None, preview: bool = False,
    ) -> dict[str, Any]:
        """Change the shared sentence or accent source of a culture in all of its voices.

        Voices that this does not concern stay as they are, also in the old form.
        """
        payload = with_way_of_speaking(
            self._current_payload(), culture_id, accent=accent, rhythm=rhythm, source=source
        )
        return self._apply(
            payload, parse_catalog(payload), set(), preview=preview, renew_form=False
        )

    def _apply(
        self,
        payload: Mapping[str, Any],
        catalog: CultureCatalog,
        wanted: Collection[str],
        *,
        preview: bool,
        renew_form: bool = True,
        provider_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        reviewed_by: str = "system",
    ) -> dict[str, Any]:
        previous = self.catalog()
        old_designs = {
            voice.slug: (culture.design_prompt(voice), culture.old_design_prompt(voice))
            for culture in previous.cultures.values() for voice in culture.voices
        }
        report: dict[str, Any] = {
            "preview": preview, "created": [], "updated": [], "reworded": [],
            "kept_edited": [], "kept_recordings": [], "recordings_dropped": [],
            "rules_added": 0, "rules_removed": 0,
        }
        try:
            with self.db.transaction():
                live_jobs = self._live_jobs()
                before = self._casting(AssignmentResolver(self.db, previous))
                expected: dict[str, str] = {}
                for culture in catalog.cultures.values():
                    for voice in culture.voices:
                        profile = self._sync_voice(
                            culture, voice, old_designs.get(voice.slug, ()), report,
                            create=culture.id in wanted, renew_form=renew_form,
                            identity=(provider_id, model_revision),
                        )
                        age = ANY if voice.age_band == "adult" else voice.age_band
                        for role in voice.roles:
                            rule_id = culture_rule_id(
                                self.project_id, voice.id, "any" if role == ANY else role
                            )
                            expected[rule_id] = f"{culture.id}:{voice.sex}:{age}:{role}"
                            if profile is not None:
                                self._sync_rule(
                                    rule_id, expected[rule_id], str(profile["id"]), reviewed_by,
                                    report,
                                )
                self._remove_rules(expected, report)
                resolver = AssignmentResolver(self.db, catalog)
                after = self._casting(resolver)
                self._count_changes(before, after, report)
                if self._live_jobs():
                    planner = InvalidationPlanner(self.db)
                    planner.resolver = resolver
                    planner.invalidate_for_assignment_change(self.project_id)
                report["jobs_cancelled"] = live_jobs - self._live_jobs()
                if preview:
                    raise _PreviewDone
                # The file comes last, so a failure above leaves both unchanged.
                write_json_atomically(self._own_path, payload)
        except _PreviewDone:
            pass
        return report

    def _live_jobs(self) -> int:
        row = self.db.fetchone(
            "SELECT COUNT(*) AS jobs FROM render_job WHERE project_id = ? "
            "AND state != 'cancelled'",
            (self.project_id,),
        )
        return int(row["jobs"]) if row is not None else 0

    def _sync_voice(
        self,
        culture: SpeechCulture,
        voice: StarterVoice,
        old_designs: tuple[str, ...],
        report: dict[str, Any],
        *,
        create: bool,
        renew_form: bool,
        identity: tuple[str, str],
    ) -> dict[str, Any] | None:
        """Create or update one catalog voice. A voice edited by the user stays as it is."""
        design = culture.design_prompt(voice)
        # The catalog still says the same, so at most the form of the description is old.
        only_form = design in old_designs
        existing = self.registry.get_profile_by_slug(self.project_id, voice.slug)
        if existing is None and not create:
            return None
        if existing is not None:
            if existing["status"] == ProfileStatus.RETIRED:
                return existing
            if _owned(existing, design):
                return existing
            if not renew_form and _owned(existing, culture.old_design_prompt(voice)):
                return existing
            if not _owned(existing, *old_designs):
                report["kept_edited"].append(voice.slug)
                return existing
            recorded = _has_recording(existing) or bool(existing["delivery_anchors"])
            if recorded and only_form or (
                _has_recording(existing) and culture.source_for(voice) == "reference"
            ):
                # The recording is the accent here. A new sentence does not make it wrong.
                report["kept_recordings"].append(voice.slug)
                return existing
            if recorded:
                report["recordings_dropped"].append(voice.slug)
            identity = (str(existing["provider_id"]), str(existing["model_revision"]))
        # Auditions made from the old description carry the old way of speaking.
        profile = self.registry.create_profile(
            self.project_id,
            slug=voice.slug,
            version=int(existing["version"]) + 1 if existing else 1,
            display_name=voice.name,
            description=f"{culture.name}: {voice.sex}, {voice.age_band}. {culture.manner}",
            archetype_id=voice.slug,
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes=_CONSENT_NOTE,
            provider_id=identity[0],
            model_revision=identity[1],
            design_instruction=design,
            supported_languages=existing["supported_languages"] if existing else ("enUS",),
        )
        if existing is None:
            report["created"].append(voice.slug)
        else:
            self.registry.retire_profile(existing["id"], replaced_by_profile_id=profile["id"])
            report["updated"].append(voice.slug)
            if only_form:
                report["reworded"].append(voice.slug)
        return profile

    def _sync_rule(
        self, rule_id: str, scope_key: str, profile_id: str, assigned_by: str,
        report: dict[str, Any],
    ) -> None:
        row = self.db.fetchone(
            "SELECT scope_key, active, reason FROM voice_assignment WHERE id = ?", (rule_id,)
        )
        if row is None:
            AssignmentResolver(self.db).add_assignment(
                self.project_id, AssignmentScope.CULTURE, scope_key, profile_id,
                reason=_RULE_REASON, assigned_by=assigned_by, assignment_id=rule_id,
            )
            report["rules_added"] += 1
        # A rule that somebody switched off stays off.
        elif row["scope_key"] != scope_key or row["reason"] == _REMOVED_REASON:
            self.db.execute(
                "UPDATE voice_assignment SET scope_key = ?, active = ?, reason = ? WHERE id = ?",
                (
                    scope_key, 1 if row["reason"] == _REMOVED_REASON else row["active"],
                    _RULE_REASON, rule_id,
                ),
            )

    def _remove_rules(self, expected: Collection[str], report: dict[str, Any]) -> None:
        prefix = culture_rule_id(self.project_id, "", "").rstrip("/") + "/"
        for rule in AssignmentResolver(self.db).list_assignments(
            self.project_id, scope_type=AssignmentScope.CULTURE
        ):
            if str(rule["id"]).startswith(prefix) and rule["id"] not in expected:
                self.db.execute(
                    "UPDATE voice_assignment SET active = 0, reason = ? WHERE id = ?",
                    (_REMOVED_REASON, rule["id"]),
                )
                report["rules_removed"] += 1

    # ------------------------------------------------------------------ reading

    def _npcs(
        self, game_flavor: str | None = None, locale: str | None = None
    ) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT n.*, (
                SELECT COUNT(*) FROM utterance u WHERE u.npc_id = n.id
            ) AS line_count
            FROM npc n
            WHERE n.project_id = ? AND (? IS NULL OR n.game_flavor = ?)
              AND (? IS NULL OR n.locale = ?)
            ORDER BY n.game_flavor, n.entity_type, n.entity_id, n.locale, n.id
            """,
            (self.project_id, game_flavor, game_flavor, locale, locale),
        )
        return [dict(row) for row in rows]

    def _casting(self, resolver: AssignmentResolver) -> dict[str, tuple[str, bool, int]]:
        """Return voice, whether it is approved, and line count of every NPC."""
        batch = resolver.for_batch(self.project_id)
        approved = {
            str(profile["id"]) for profile in self.registry.list_profiles(self.project_id)
            if voice_is_eligible(profile)
        }
        casting: dict[str, tuple[str, bool, int]] = {}
        for npc in self._npcs():
            try:
                voice = batch.resolve_npc(self.project_id, npc["id"]).voice_profile_id
            except AssignmentResolutionError:
                voice = ""
            casting[npc["id"]] = (voice, voice in approved, int(npc["line_count"]))
        return casting

    @staticmethod
    def _count_changes(
        before: Mapping[str, tuple[str, bool, int]],
        after: Mapping[str, tuple[str, bool, int]],
        report: dict[str, Any],
    ) -> None:
        changed = [npc for npc, (voice, *_) in after.items() if voice != before[npc][0]]
        report["speakers_changed"] = len(changed)
        report["lines_changed"] = sum(after[npc][2] for npc in changed)
        # These lines could be rendered before, and now wait for somebody to approve the voice.
        report["lines_waiting_for_approval"] = sum(
            after[npc][2] for npc in changed if before[npc][1] and not after[npc][1]
        )

    def overview(
        self, *, engine_id: str, game_flavor: str | None = None, locale: str | None = None
    ) -> dict[str, Any]:
        """List cultures with speakers, lines and voices, and speakers that have none.

        `engine_id` is the speech engine whose ability to produce the accents is judged.
        """
        catalog = self.catalog()
        engines = self._engine_facts()
        # Later versions follow earlier ones, so the newest version of a voice remains.
        profiles: dict[str, dict[str, Any]] = {}
        approved: set[str] = set()
        for profile in self.registry.list_profiles(self.project_id):
            profiles[str(profile["slug"])] = profile
            if voice_is_eligible(profile):
                approved.add(str(profile["id"]))
        checks = self.accent_checks.for_profiles(profiles.values())
        npcs, lines, waiting = Counter[str](), Counter[str](), Counter[str]()
        missing: dict[tuple[str, str], dict[str, Any]] = {}
        batch = AssignmentResolver(self.db).for_batch(self.project_id)
        for row in self._npcs(game_flavor, locale):
            count = int(row["line_count"])
            match = identify_culture(catalog, row)
            if match.culture_id is None:
                race = str(row["race"] or "") if match.basis == "race_unknown" else ""
                group = missing.setdefault((match.basis, race), {
                    "reason": match.basis, "race": race or None,
                    "explanation": match.explanation, "speakers": 0, "lines": 0, "examples": [],
                })
                group["speakers"] += 1
                group["lines"] += count
                if len(group["examples"]) < _SAMPLE_SIZE:
                    zones, subzones = npc_places(row)
                    group["examples"].append({
                        "speaker_key":
                            f"{row['game_flavor']}:{row['entity_type']}:{row['entity_id']}",
                        "name": row["name"], "faction": row["faction"],
                        "zones": [*subzones, *zones], "lines": count,
                    })
                continue
            npcs[match.culture_id] += 1
            lines[match.culture_id] += count
            try:
                voice = batch.resolve_npc(self.project_id, str(row["id"])).voice_profile_id
            except AssignmentResolutionError:
                voice = ""
            if voice not in approved:
                waiting[match.culture_id] += count
        orphan = self.db.fetchone(
            """
            SELECT COUNT(*) AS lines, COUNT(DISTINCT speaker_key) AS speakers FROM utterance
            WHERE project_id = ? AND npc_id IS NULL AND (? IS NULL OR game_flavor = ?)
              AND (? IS NULL OR locale = ?)
            """,
            (self.project_id, game_flavor, game_flavor, locale, locale),
        )
        if orphan is not None and orphan["lines"]:
            missing[("speaker_not_imported", "")] = {
                "reason": "speaker_not_imported", "race": None,
                "explanation": "the source has lines but no entry for the speaker",
                "speakers": int(orphan["speakers"]), "lines": int(orphan["lines"]),
                "examples": [],
            }

        rows = []
        for culture in catalog.cultures.values():
            voices = []
            for voice in culture.voices:
                profile = profiles.get(voice.slug)
                voices.append({
                    "slug": voice.slug, "name": voice.name, "sex": voice.sex,
                    "age_band": voice.age_band, "roles": list(voice.roles),
                    "profile_id": str(profile["id"]) if profile else None,
                    "status": str(profile["status"]) if profile else "not_created",
                    "approved": bool(profile) and str(profile["id"]) in approved,
                    "accent": (
                        checks[str(profile["id"])] if profile
                        else {"status": AccentStatus.UNVERIFIED.value}
                    ),
                    "accent_support": accent_support(
                        engines, engine_id, source=culture.source_for(voice),
                        tag=culture.accent_tag, has_recording=_has_recording(profile),
                    ).to_dict(),
                })
            created = [v for v in voices if v["profile_id"]]
            support = accent_support(
                engines, engine_id, source=culture.accent_source, tag=culture.accent_tag
            )
            rows.append({
                **culture.to_dict(),
                "npcs": npcs[culture.id],
                "lines": lines[culture.id],
                "lines_without_approved_voice": waiting[culture.id],
                "voices": voices,
                "voices_created": len(created),
                "voices_approved": sum(v["approved"] for v in voices),
                "accent_support": support.to_dict(),
                "accent_problems": sum(
                    not v["accent_support"]["achievable"] for v in (created or voices)
                ),
                "accent_checks": dict(Counter(v["accent"]["status"] for v in created)),
                "accent_mismatches": sum(
                    v["accent"]["status"] == AccentStatus.MEASURED and not v["accent"]["matches"]
                    for v in created
                ),
                "other_engines": [] if support.achievable else self._other_engines(
                    engines, engine_id, culture.accent_tag
                ),
            })
        return {
            "cultures": rows,
            "without_culture": sorted(missing.values(), key=lambda g: (-g["lines"], g["reason"])),
            "project_catalog": self._own_path.is_file(),
            "newer_catalog_available": self._newer_catalog(),
            "engine_id": engine_id,
            "engine_note": engines[engine_id].note if engine_id in engines else "",
        }

    @staticmethod
    def _other_engines(
        engines: Mapping[str, Any], current: str, tag: str
    ) -> list[dict[str, str]]:
        """Name ways to reach an accent that are not known to fail. Most are only untested."""
        ways = []
        for engine_id in engines:
            for source in ACCENT_SOURCES:
                support: AccentSupport = accent_support(
                    engines, engine_id, source=source, tag=tag,
                    has_recording=source == "reference",
                )
                if support.achievable and (engine_id != current or source == "reference"):
                    ways.append({"engine": engine_id, "source": source, "state": support.state})
        return ways

    def review_accent(
        self, slug: str, status: str, *, checked_by: str, matches: bool | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record what a measurement or a listening person found for the current version."""
        profile = self.registry.get_profile_by_slug(self.project_id, slug)
        if profile is None or profile["status"] == ProfileStatus.RETIRED:
            raise KeyError(f"No active voice {slug!r} in this project")
        return {
            "slug": slug, "version": profile["version"],
            **self.accent_checks.record(
                profile, status, checked_by=checked_by, matches=matches, note=note
            ),
        }

    def text_context(self, *, dialect_wording: bool) -> Callable[[str], dict[str, str]] | None:
        """Return what a text model may know about a speaker, if the project uses cultures."""
        if not AssignmentResolver(self.db).list_assignments(
            self.project_id, scope_type=AssignmentScope.CULTURE
        ):
            return None
        catalog = self.catalog()

        def describe(npc_id: str) -> dict[str, str]:
            row = self.db.fetchone("SELECT * FROM npc WHERE id = ?", (npc_id,))
            match = identify_culture(catalog, dict(row)) if row is not None else None
            if match is None or match.culture_id is None:
                return {}
            culture = catalog.cultures[match.culture_id]
            context = {"speech_culture": f"{culture.name}. {culture.manner}"}
            if dialect_wording:
                phrases = ", ".join(repr(phrase) for phrase in culture.phrases)
                context["dialect_wording"] = " ".join(filter(None, (
                    culture.accent, f"Typical phrases: {phrases}." if phrases else "",
                    f"Avoid: {culture.avoid}",
                )))
            return context

        return describe

    def explain(
        self, speaker_key: str, *, engine_id: str, locale: str | None = None
    ) -> dict[str, Any]:
        """Say which culture one speaker has, which facts decided it, and who speaks."""
        parts = speaker_key.strip().lower().split(":")
        if len(parts) != 3 or not (parts[2].isascii() and parts[2].isdigit()):
            raise ValueError("Enter a speaker key such as classic_era:creature:1234")
        found = self.db.fetchone(
            """
            SELECT * FROM npc
            WHERE project_id = ? AND game_flavor = ? AND entity_type = ? AND entity_id = ?
              AND (? IS NULL OR locale = ?)
            ORDER BY locale, id LIMIT 1
            """,
            (self.project_id, parts[0], parts[1], int(parts[2]), locale, locale),
        )
        if found is None:
            raise KeyError(f"No speaker {speaker_key.strip()!r} in this project")
        npc = dict(found)
        catalog = self.catalog()
        match = identify_culture(catalog, npc)
        zones, subzones = npc_places(npc)
        try:
            voice = AssignmentResolver(self.db).resolve_npc(self.project_id, str(npc["id"]))
        except AssignmentResolutionError:
            voice = None
        profile = self.registry.require_profile(voice.voice_profile_id) if voice else None
        culture = catalog.cultures[match.culture_id] if match.culture_id else None
        # A voice may come from a more general culture, whose accent it then has.
        speaking = next((
            (owner, starter) for owner in catalog.cultures.values() for starter in owner.voices
            if profile is not None and starter.slug == profile["slug"]
        ), None)
        return {
            "speaker_key": ":".join(parts),
            "name": npc["name"],
            "facts": {
                "race": npc["race"], "sex": npc["sex"], "faction": npc["faction"],
                "zones": list(zones), "subzones": list(subzones),
            },
            **match.to_dict(),
            "culture": culture.to_dict() if culture else None,
            "fallbacks": list(catalog.chain(culture.id))[1:] if culture else [],
            "voice": {
                "profile_id": voice.voice_profile_id,
                "slug": profile["slug"],
                "name": profile["display_name"],
                "approved": voice_is_eligible(profile),
                "scope": voice.winning_scope.value,
                "explanation": voice.explanation,
                "accent": self.accent_checks.for_profiles([profile])[str(profile["id"])],
                "accent_support": accent_support(
                    self._engine_facts(), engine_id, source=speaking[0].source_for(speaking[1]),
                    tag=speaking[0].accent_tag, has_recording=_has_recording(profile),
                ).to_dict() if speaking else None,
            } if voice and profile else None,
        }


__all__ = ["CultureCasting"]
