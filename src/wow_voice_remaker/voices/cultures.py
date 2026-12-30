"""Speech cultures: which way of speaking a race, faction or place has, and why.

A culture describes accent, rhythm and manner in words. It never names a performer or an
existing character. The catalog is data (`recipes/speech_cultures.json`); this module loads
it, checks it and derives the culture of one speaker from facts the source contains.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from wow_voice_remaker.config import default_recipes_dir
from wow_voice_remaker.domain import RecipeValidationError, strict_json_loads
from wow_voice_remaker.voices.accents import ACCENT_SOURCES, AccentEngine, parse_engines

CATALOG_FILE = "speech_cultures.json"
EVIDENCE_LEVELS: tuple[str, ...] = ("wiki", "player_opinion", "design_choice", "unverified")
ACCENT_STRENGTHS: frozenset[str] = frozenset({"none", "light", "medium", "strong"})
SEXES: tuple[str, ...] = ("male", "female", "neutral")
AGE_BANDS: frozenset[str] = frozenset({"young", "adult", "elderly"})
PITCHES: frozenset[str] = frozenset({"low", "mid", "high"})
TEXTURES: frozenset[str] = frozenset({"smooth", "rough", "breathy", "resonant"})
PACES: frozenset[str] = frozenset({"slow", "measured", "brisk"})

# Marks profiles created from this catalog.
CULTURE_VOICE_PREFIX = "culture."
# Older descriptions name the character first. Accent and rhythm follow this marker.
SPEECH_MARKER = "Way of speaking:"
_AGE_WORDS = {"young": "Young adult", "adult": "Adult", "elderly": "Elderly"}
_SEX_WORDS = {"male": "male", "female": "woman"}
ANY = "*"

_CULTURE_ID_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_NPC_RE = re.compile(r"[a-z_]+:[0-9]+")
_CULTURE_KEYS = frozenset({
    "id", "name", "parent", "match", "accent", "accent_tag", "accent_source", "accent_strength",
    "rhythm", "pace", "tendencies", "manner", "phrases", "avoid", "evidence", "voices",
})
_MATCH_KEYS = (
    "races", "factions", "home_factions", "zones", "subzones", "npcs",
)
_VOICE_KEYS = frozenset({"id", "name", "sex", "age_band", "roles", "character", "accent_source"})


def place_key(name: str) -> str:
    """Compare faction and place names without case, punctuation or a leading article."""
    words = re.sub(r"[’'`]", "", name.casefold())
    words = " ".join(re.sub(r"[^\w]+", " ", words).split())
    return words.removeprefix("the ")


@dataclass(frozen=True, slots=True)
class StarterVoice:
    """One original voice design. The culture supplies its accent."""

    id: str
    name: str
    sex: str
    age_band: str
    roles: tuple[str, ...]
    character: str
    # Overrides the source of the culture, for example for a voice with its own recording.
    accent_source: str | None = None

    @property
    def slug(self) -> str:
        return CULTURE_VOICE_PREFIX + self.id

    @property
    def own_description(self) -> str:
        """The part of a description that belongs to this voice: age, sex and character."""
        sex = _SEX_WORDS.get(self.sex)
        return f"{_AGE_WORDS[self.age_band]} {sex}. {self.character}" if sex else self.character


@dataclass(frozen=True, slots=True)
class SpeechCulture:
    """How one group speaks, which speakers belong to it, and how sure we are."""

    id: str
    name: str
    parent: str | None
    match: Mapping[str, tuple[str, ...]]
    factions_identify_race: bool
    accent: str
    accent_tag: str
    accent_source: str
    accent_strength: str
    rhythm: str
    pace: str
    tendencies: Mapping[str, Mapping[str, str]]
    manner: str
    phrases: tuple[str, ...]
    avoid: str
    evidence: str
    evidence_note: str
    sources: tuple[str, ...]
    voices: tuple[StarterVoice, ...]

    @property
    def way_of_speaking(self) -> str:
        return f"{self.accent} {self.rhythm}".strip()

    def design_prompt(self, voice: StarterVoice) -> str:
        """Join the accent shared by the culture with the description of one voice.

        The rhythm is left out, see "How a voice is described" in docs/SPEECH_CULTURES.md.
        """
        return f"{self._tag_for(voice)}{self.accent} {voice.own_description}"

    def old_design_prompt(self, voice: StarterVoice) -> str:
        """The form of earlier versions, to recognize voices that nobody edited since."""
        return (
            f"{voice.character} {SPEECH_MARKER} {self._tag_for(voice)}{self.way_of_speaking}"
        )

    def _tag_for(self, voice: StarterVoice) -> str:
        by_tag = self.accent_tag and self.source_for(voice) == "tag"
        return f"{self.accent_tag.capitalize()}. " if by_tag else ""

    def source_for(self, voice: StarterVoice) -> str:
        return voice.accent_source or self.accent_source

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "parent": self.parent,
            "accent": self.accent,
            "accent_tag": self.accent_tag,
            "accent_source": self.accent_source,
            "accent_strength": self.accent_strength,
            "rhythm": self.rhythm,
            "pace": self.pace,
            "tendencies": {sex: dict(values) for sex, values in self.tendencies.items()},
            "manner": self.manner,
            "phrases": list(self.phrases),
            "avoid": self.avoid,
            "evidence": self.evidence,
            "evidence_note": self.evidence_note,
            "sources": list(self.sources),
        }


@dataclass(frozen=True, slots=True)
class CultureMatch:
    """The culture of one speaker, or the missing fact that prevents a decision."""

    culture_id: str | None
    basis: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "culture_id": self.culture_id,
            "basis": self.basis,
            "explanation": self.explanation,
        }


@dataclass(frozen=True, slots=True)
class CultureCatalog:
    """Validated cultures with the lookup tables used to place a speaker."""

    cultures: Mapping[str, SpeechCulture]
    role_groups: Mapping[str, str]
    engines: Mapping[str, AccentEngine]
    _index: Mapping[tuple[str, str], tuple[str, ...]] = field(repr=False)

    def chain(self, culture_id: str) -> tuple[str, ...]:
        """Return the culture followed by its fallbacks, ending with the most general one."""
        found: list[str] = []
        current: str | None = culture_id
        while current is not None and current in self.cultures:
            found.append(current)
            current = self.cultures[current].parent
        return tuple(found)

    def culture_of_voice(self, slug: str) -> SpeechCulture | None:
        """Return the culture named in a slug such as `culture.dwarf.wildhammer.male_1`."""
        name = slug.removeprefix(CULTURE_VOICE_PREFIX)
        while name and name != slug:
            name = name.rpartition(".")[0]
            if name in self.cultures:
                return self.cultures[name]
        return None

    def roles_for(self, role: str | None) -> tuple[str, ...]:
        """Return a role and the wider group that shares a starter voice with it."""
        if not role:
            return ()
        group = self.role_groups.get(role)
        return (role,) if group is None or group == role else (role, group)

    def covers_race(self, race: str | None) -> bool:
        return ("races", race or "") in self._index

    def _common_ancestor(self, culture_ids: Iterable[str]) -> str:
        chains = [self.chain(culture_id) for culture_id in culture_ids]
        return next(c for c in chains[0] if all(c in chain for chain in chains))

    def identify(
        self,
        *,
        race: str | None,
        faction: str | None = None,
        zones: Iterable[str] = (),
        subzones: Iterable[str] = (),
        npc_key: str = "",
    ) -> CultureMatch:
        """Place a speaker: named NPC, membership, subzone, zone, home faction, then race.

        A place or faction only chooses between the cultures of the speaker's own race.
        Places that point to different cultures yield the closest culture they share.
        """
        pinned = self._index.get(("npcs", npc_key.strip().lower()))
        if pinned:
            return CultureMatch(pinned[0], "npc", f"the catalog lists {npc_key} itself")

        faction_key = place_key(faction or "")
        if race is None:
            named = [
                c for c in self._index.get(("factions", faction_key), ())
                if self.cultures[c].factions_identify_race
            ]
            if named:
                return CultureMatch(
                    named[0], "faction", f"the race is missing, but faction {faction!r} names it"
                )
            return CultureMatch(None, "race_missing", "the source does not state a race")
        owner = self._index.get(("races", race))
        if owner is None:
            return CultureMatch(None, "race_unknown", f"no culture covers race {race!r}")

        def matching(kind: str, names: Iterable[str]) -> dict[str, list[str]]:
            found: dict[str, list[str]] = {}
            for name in names:
                for culture_id in self._index.get((kind, place_key(name)), ()):
                    if owner[0] in self.chain(culture_id):
                        found.setdefault(culture_id, []).append(name)
            return found

        zone_names = tuple(zones)
        steps = (
            ("faction", "factions", (faction,) if faction else ()),
            # Some sources write a town or camp into the zone field.
            ("subzone", "subzones", (*subzones, *zone_names)),
            ("zone", "zones", zone_names),
            ("home_faction", "home_factions", (faction,) if faction else ()),
        )
        for basis, kind, names in steps:
            found = matching(kind, names)
            if not found:
                continue
            label = basis.replace("_", " ")
            evidence = ", ".join(sorted({repr(n) for hits in found.values() for n in hits}))
            if len(found) == 1:
                return CultureMatch(
                    next(iter(found)), basis, f"race {race!r} with {label} {evidence}"
                )
            shared = self._common_ancestor(sorted(found))
            return CultureMatch(
                shared, basis,
                f"race {race!r} with {label}s {evidence} leads to {', '.join(sorted(found))}; "
                f"using what they share",
            )
        return CultureMatch(owner[0], "race", f"race {race!r}; no faction or place narrows it")


def _fail(context: str, message: str) -> RecipeValidationError:
    return RecipeValidationError(f"{context}: {message}")


def _object(raw: Any, allowed: Iterable[str], context: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _fail(context, "must be a JSON object")
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise _fail(context, f"unknown field(s) {', '.join(unknown)}")
    return raw


def _text(raw: Mapping[str, Any], key: str, context: str, *, optional: bool = False) -> str:
    value = raw.get(key)
    if value is None and optional:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise _fail(context, f"{key!r} must be non-empty text")
    return " ".join(value.split())


def _texts(raw: Mapping[str, Any], key: str, context: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise _fail(context, f"{key!r} must be a list of non-empty texts")
    return tuple(v.strip() for v in value)


def _choice(value: Any, allowed: Iterable[str], key: str, context: str) -> str:
    if value not in tuple(allowed):
        raise _fail(context, f"{key!r} must be one of {', '.join(sorted(allowed))}")
    return str(value)


def _parse_voice(raw: Any, culture_id: str, context: str) -> StarterVoice:
    data = _object(raw, _VOICE_KEYS, context)
    voice_id = _text(data, "id", context)
    context = f"voice {voice_id}"
    if not _CULTURE_ID_RE.fullmatch(voice_id) or not voice_id.startswith(f"{culture_id}."):
        raise _fail(context, f"id must start with {culture_id + '.'!r}")
    roles = _texts(data, "roles", context) or (ANY,)
    if any(role != ANY and not _TOKEN_RE.fullmatch(role) for role in roles):
        raise _fail(context, "'roles' must be lowercase words or '*'")
    character = _text(data, "character", context)
    if SPEECH_MARKER in character:
        raise _fail(context, "the accent belongs to the culture, not to 'character'")
    return StarterVoice(
        id=voice_id,
        name=_text(data, "name", context),
        sex=_choice(data.get("sex"), SEXES, "sex", context),
        age_band=_choice(data.get("age_band", "adult"), AGE_BANDS, "age_band", context),
        roles=roles,
        character=character,
        accent_source=(
            _choice(data["accent_source"], ACCENT_SOURCES, "accent_source", context)
            if "accent_source" in data else None
        ),
    )


def _parse_culture(raw: Any, known: Mapping[str, SpeechCulture], position: int) -> SpeechCulture:
    data = _object(raw, _CULTURE_KEYS, f"cultures[{position}]")
    culture_id = _text(data, "id", f"cultures[{position}]")
    context = f"culture {culture_id}"
    if not _CULTURE_ID_RE.fullmatch(culture_id):
        raise _fail(context, "id must use lowercase words separated by dots")
    if culture_id in known:
        raise _fail(context, "is defined twice")
    parent_id = _text(data, "parent", context, optional=True) or None
    if parent_id is not None and parent_id not in known:
        raise _fail(context, f"parent {parent_id!r} must be defined before it")
    parent = known[parent_id] if parent_id else None

    match = _object(
        data.get("match"), (*_MATCH_KEYS, "factions_identify_race"), f"{context} match"
    )
    rules = {key: _texts(match, key, f"{context} match") for key in _MATCH_KEYS}
    if parent is None and not rules["races"]:
        raise _fail(context, "a culture without a parent must name its races")
    if not any(rules.values()):
        raise _fail(context, "needs at least one matching rule")
    if not all(_TOKEN_RE.fullmatch(race) for race in rules["races"]):
        raise _fail(context, "'races' must use lowercase tokens such as night_elf")
    if not all(_NPC_RE.fullmatch(npc) for npc in rules["npcs"]):
        raise _fail(context, "'npcs' must look like creature:1234")
    if not all(place_key(name) for kind in _MATCH_KEYS for name in rules[kind]):
        raise _fail(context, "contains a name without letters or digits")
    identify = match.get("factions_identify_race", False)
    if type(identify) is not bool:
        raise _fail(context, "'factions_identify_race' must be true or false")

    evidence = _object(data.get("evidence"), ("level", "sources", "note"), f"{context} evidence")
    level = _choice(evidence.get("level"), EVIDENCE_LEVELS, "level", f"{context} evidence")
    sources = _texts(evidence, "sources", f"{context} evidence")
    for url in sources:
        if urlparse(url).scheme != "https" or not urlparse(url).netloc:
            raise _fail(context, f"evidence source {url!r} must be an https URL")
    if level in ("wiki", "player_opinion") and not sources:
        raise _fail(context, f"evidence level {level!r} needs a source URL")

    tendencies: dict[str, dict[str, str]] = {}
    raw_tendencies = _object(data.get("tendencies", {}), SEXES, f"{context} tendencies")
    for sex, values in raw_tendencies.items():
        entry = _object(values, ("pitch", "texture"), f"{context} tendencies {sex}")
        tendencies[sex] = {
            "pitch": _choice(entry.get("pitch"), PITCHES, "pitch", context),
            "texture": _choice(entry.get("texture"), TEXTURES, "texture", context),
        }

    raw_voices = data.get("voices", [])
    if not isinstance(raw_voices, list):
        raise _fail(context, "'voices' must be a list")
    inherited = parent is not None
    return SpeechCulture(
        id=culture_id,
        name=_text(data, "name", context),
        parent=parent_id,
        match=rules,
        factions_identify_race=identify,
        accent=_text(data, "accent", context, optional=inherited)
        or (parent.accent if parent else ""),
        # An empty tag says that the culture has no regional accent.
        accent_tag=(
            _text(data, "accent_tag", context) if data.get("accent_tag")
            else (parent.accent_tag if parent and "accent_tag" not in data else "")
        ),
        accent_source=_choice(
            data.get("accent_source") or (parent.accent_source if parent else "prompt"),
            ACCENT_SOURCES, "accent_source", context,
        ),
        accent_strength=_choice(
            data.get("accent_strength") or (parent.accent_strength if parent else None),
            ACCENT_STRENGTHS, "accent_strength", context,
        ),
        rhythm=_text(data, "rhythm", context, optional=inherited)
        or (parent.rhythm if parent else ""),
        pace=_choice(
            data.get("pace") or (parent.pace if parent else None), PACES, "pace", context
        ),
        tendencies=tendencies or (dict(parent.tendencies) if parent else {}),
        manner=_text(data, "manner", context),
        phrases=_texts(data, "phrases", context),
        avoid=_text(data, "avoid", context, optional=inherited)
        or (parent.avoid if parent else ""),
        evidence=level,
        evidence_note=_text(evidence, "note", f"{context} evidence", optional=True),
        sources=sources,
        voices=tuple(
            _parse_voice(voice, culture_id, f"{context} voices[{idx}]")
            for idx, voice in enumerate(raw_voices)
        ),
    )


def parse_catalog(payload: Any) -> CultureCatalog:
    """Validate a parsed catalog, including names that would make a match ambiguous."""
    data = _object(
        payload, ("schema_version", "policy_note", "role_groups", "accent_engines", "cultures"),
        "speech cultures",
    )
    entries = data.get("cultures")
    if not isinstance(entries, list) or not entries:
        raise _fail("speech cultures", "'cultures' must be a non-empty list")

    cultures: dict[str, SpeechCulture] = {}
    for position, raw in enumerate(entries):
        culture = _parse_culture(raw, cultures, position)
        cultures[culture.id] = culture

    role_groups: dict[str, str] = {}
    raw_groups = data.get("role_groups", {})
    if not isinstance(raw_groups, dict):
        raise _fail("role_groups", "must be a JSON object")
    for group in raw_groups:
        for role in _texts(raw_groups, group, "role_groups"):
            if role_groups.setdefault(role, group) != group:
                raise _fail("role_groups", f"{role!r} belongs to two groups")

    voice_ids = [voice.id for culture in cultures.values() for voice in culture.voices]
    if len(voice_ids) != len(set(voice_ids)):
        raise _fail("speech cultures", "voice ids must be unique")

    index: dict[tuple[str, str], tuple[str, ...]] = {}
    catalog = CultureCatalog(
        cultures=cultures, role_groups=role_groups,
        engines=parse_engines(data.get("accent_engines", {})), _index=index,
    )
    for culture in cultures.values():
        root = catalog.chain(culture.id)[-1]
        for kind in _MATCH_KEYS:
            for name in culture.match[kind]:
                key = (kind, name if kind in ("races", "npcs") else place_key(name))
                others = [c for c in index.get(key, ()) if c != culture.id]
                # One race may read a place differently from another, but never in two ways.
                if any(
                    kind in ("races", "npcs")
                    or catalog.chain(c)[-1] == root
                    or (kind == "factions" and culture.factions_identify_race
                        and cultures[c].factions_identify_race)
                    for c in others
                ):
                    raise _fail(
                        f"culture {culture.id}", f"{kind} {name!r} already leads to {others[0]}"
                    )
                index[key] = (*others, culture.id)
    return catalog


@lru_cache(maxsize=8)
def _load_cached(path: Path, _mtime_ns: int, _size: int) -> CultureCatalog:
    return parse_catalog(read_catalog_json(path))


def read_catalog_json(path: Path) -> dict[str, Any]:
    """Read a catalog file for editing. `parse_catalog` performs the validation."""
    try:
        return strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise RecipeValidationError(f"Cannot read speech cultures from {path}: {exc}") from exc


def load_catalog(path: Path | str | None = None) -> CultureCatalog:
    """Load a catalog file, by default the one shipped with the studio."""
    file_path = Path(path).expanduser() if path else default_recipes_dir() / CATALOG_FILE
    try:
        stat = file_path.stat()
    except OSError as exc:
        raise RecipeValidationError(f"Speech cultures not found: {file_path}") from exc
    return _load_cached(file_path.resolve(), stat.st_mtime_ns, stat.st_size)


def with_way_of_speaking(
    payload: Mapping[str, Any], culture_id: str, *, accent: str | None = None,
    rhythm: str | None = None, source: str | None = None,
) -> dict[str, Any]:
    """Return catalog data with a new accent or rhythm sentence, or accent source."""
    given = {"accent": accent, "rhythm": rhythm, "accent_source": source}
    changes = {key: " ".join(text.split()) for key, text in given.items() if text is not None}
    if not changes or not all(changes.values()):
        raise ValueError("Enter a new accent sentence, rhythm sentence or accent source")
    entries = [
        {**entry, **changes} if entry.get("id") == culture_id else entry
        for entry in payload["cultures"]
    ]
    if all(entry.get("id") != culture_id for entry in entries):
        raise KeyError(f"Unknown speech culture: {culture_id!r}")
    return {**payload, "cultures": entries}


def project_catalog_path(db_path: Path | str) -> Path:
    """The project's own copy keeps its casting stable when the studio is updated."""
    return Path(db_path).parent / CATALOG_FILE


def load_project_catalog(db_path: Path | str) -> CultureCatalog:
    """Load the project's copy, or the shipped catalog before any culture was added."""
    own = project_catalog_path(db_path)
    return load_catalog(own if own.is_file() else None)


def culture_delivery(
    db_path: Path | str, archetype_id: object, design_instruction: object
) -> str:
    """Return the part of a catalog voice that belongs to its culture, or an empty string."""
    slug, design = str(archetype_id or ""), str(design_instruction or "")
    if not slug.startswith(CULTURE_VOICE_PREFIX):
        return ""
    if SPEECH_MARKER in design:
        return design.partition(SPEECH_MARKER)[2].strip()
    culture = load_project_catalog(db_path).culture_of_voice(slug)
    for voice in culture.voices if culture else ():
        if voice.slug == slug and design.endswith(voice.own_description):
            return design.removesuffix(voice.own_description).strip()
    return ""


__all__ = [
    "AGE_BANDS",
    "ANY",
    "CATALOG_FILE",
    "CULTURE_VOICE_PREFIX",
    "CultureCatalog",
    "CultureMatch",
    "EVIDENCE_LEVELS",
    "SPEECH_MARKER",
    "SpeechCulture",
    "StarterVoice",
    "culture_delivery",
    "load_catalog",
    "load_project_catalog",
    "parse_catalog",
    "place_key",
    "project_catalog_path",
    "read_catalog_json",
    "with_way_of_speaking",
]
