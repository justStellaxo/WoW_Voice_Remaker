"""Where the accent of a voice comes from, whether an engine can produce it, and who checked it.

Describing an accent does not make an engine speak it. A culture therefore names its accent
source, the catalog records what is known about each engine, and every voice version has a
check that starts as unverified.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import (
    AccentStatus,
    RecipeValidationError,
    strict_json_loads,
    utc_now_iso,
)

# prompt: the engine follows the description. tag: it takes a short accent label.
# reference: it copies the accent of a recording that somebody was allowed to provide.
ACCENT_SOURCES: tuple[str, ...] = ("prompt", "tag", "reference")
ENGINE_RESULTS: tuple[str, ...] = ("works", "fails", "untested", "unsupported")

CHECKS_FILE = "voice_accents.json"
_AUTOMATIC_REVIEWERS = frozenset({"system", "auto", "automatic", "cli", "bot"})


@dataclass(frozen=True, slots=True)
class AccentEngine:
    """What is known about one speech engine and accents."""

    engine_id: str
    results: Mapping[str, str]
    native: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    measured: tuple[str, ...] = ()  # The accents behind a "works" or "fails" for prompts and tags.
    ignored: tuple[str, ...] = ()  # Accents that failed although others work.
    note: str = ""


@dataclass(frozen=True, slots=True)
class AccentSupport:
    """Whether an engine can give a culture its accent, and how we know."""

    state: str
    source: str
    explanation: str

    @property
    def achievable(self) -> bool:
        return self.state not in ("not_achievable", "recording_missing")

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state, "source": self.source, "achievable": self.achievable,
            "explanation": self.explanation,
        }


def parse_engines(raw: Any) -> dict[str, AccentEngine]:
    """Validate the `accent_engines` section of the catalog."""
    if not isinstance(raw, dict):
        raise RecipeValidationError("accent_engines: must be a JSON object")
    engines: dict[str, AccentEngine] = {}
    for engine_id, entry in raw.items():
        lists = ("native", "tags", "measured", "ignored")
        if not isinstance(entry, dict) or set(entry) - {*ACCENT_SOURCES, *lists, "note"}:
            raise RecipeValidationError(f"accent_engines {engine_id}: unknown or invalid fields")
        results = {source: entry.get(source, "untested") for source in ACCENT_SOURCES}
        if any(result not in ENGINE_RESULTS for result in results.values()):
            raise RecipeValidationError(
                f"accent_engines {engine_id}: results must be one of {', '.join(ENGINE_RESULTS)}"
            )
        values = {key: entry.get(key, []) for key in lists}
        if not all(
            isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)
            for value in values.values()
        ) or not isinstance(entry.get("note", ""), str):
            raise RecipeValidationError(f"accent_engines {engine_id}: expected lists of texts")
        engines[engine_id] = AccentEngine(
            engine_id, results, **{key: tuple(value) for key, value in values.items()},
            note=entry.get("note", ""),
        )
    return engines


def accent_support(
    engines: Mapping[str, AccentEngine], engine_id: str, *, source: str, tag: str,
    has_recording: bool = False,
) -> AccentSupport:
    """Judge one accent on one engine. An existing recording replaces the declared source."""
    if has_recording:
        source = "reference"
    if not tag:
        return AccentSupport("not_needed", source, "this culture has no regional accent")
    engine = engines.get(engine_id) or AccentEngine(
        engine_id, dict.fromkeys(ACCENT_SOURCES, "untested")
    )
    result = engine.results[source]
    if source == "reference":
        if result in ("fails", "unsupported"):
            return AccentSupport(
                "not_achievable", source, f"{engine_id} cannot copy the accent of a recording"
            )
        if not has_recording:
            return AccentSupport(
                "recording_missing", source, f"needs a rights-cleared recording with a {tag}"
            )
    elif tag in engine.native:
        return AccentSupport("native", source, f"{engine_id} speaks with a {tag} by default")
    elif source == "tag" and result != "unsupported" and engine.tags and tag not in engine.tags:
        return AccentSupport("not_achievable", source, f"{engine_id} has no tag for a {tag}")
    elif tag in engine.ignored:
        return AccentSupport(
            "not_achievable", source, f"{engine_id} was measured to ignore a {tag} in a {source}"
        )
    elif result == "works" and engine.measured and tag not in engine.measured:
        return AccentSupport(
            "untested", source,
            f"{engine_id} follows some accents in a {source}, but nobody has tested a {tag}",
        )
    if result == "works":
        return AccentSupport("works", source, f"{engine_id} was measured to follow a {source}")
    if result == "untested":
        return AccentSupport("untested", source, f"nobody has tested {engine_id} with a {source}")
    if result == "unsupported":
        why = f"{engine_id} takes no accent from a {source}"
    elif tag in engine.measured:
        why = f"{engine_id} was measured to ignore a {tag} in a {source}"
    else:
        why = f"{engine_id} ignored other accents in a {source}; a {tag} was not measured"
    return AccentSupport("not_achievable", source, why)


def write_json_atomically(path: Path, payload: Any) -> None:
    """Replace a JSON file in one step, so readers never see half of it."""
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


class AccentChecks:
    """Accent checks of a project, kept beside its database.

    A check belongs to one exact voice version. Any change to the voice makes it unverified.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(db_path).parent / CHECKS_FILE

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            data = strict_json_loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            raise RecipeValidationError(f"Cannot read accent checks: {exc}") from exc
        if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
            raise RecipeValidationError("Accent checks must be a JSON object")
        return data

    def for_profiles(self, profiles: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        """Return the check of each voice version by profile ID."""
        stored = self._read()
        checks = {}
        for profile in profiles:
            entry = stored.get(str(profile["id"]), {})
            current = (
                entry.get("voice_revision") == profile["profile_revision_hash"]
                and entry.get("status") in set(AccentStatus)
            )
            checks[str(profile["id"])] = {
                "status": entry["status"] if current else AccentStatus.UNVERIFIED.value,
                "matches": entry.get("matches") if current else None,
                "note": entry.get("note", "") if current else "",
                "checked_by": entry.get("checked_by") if current else None,
                "checked_at": entry.get("checked_at") if current else None,
            }
        return checks

    def record(
        self, profile: Mapping[str, Any], status: str, *, checked_by: str,
        matches: bool | None = None, note: str = "",
    ) -> dict[str, Any]:
        """Store a check. Only a named person can confirm an accent by ear."""
        reviewer = checked_by.strip()
        if status not in set(AccentStatus):
            raise ValueError(f"Accent status must be one of {', '.join(AccentStatus)}")
        if not reviewer:
            raise ValueError("Say who or what checked the accent")
        if status == AccentStatus.CONFIRMED_BY_EAR:
            if reviewer.casefold() in _AUTOMATIC_REVIEWERS:
                raise ValueError("Only a person who listened can confirm an accent by ear")
            if matches is False:
                raise ValueError("An accent that does not match cannot be confirmed")
            matches = True
        elif status == AccentStatus.MEASURED and matches is None:
            raise ValueError("Say whether the measurement matches the intended accent")
        elif status == AccentStatus.UNVERIFIED:
            matches = None
        stored = self._read()
        stored[str(profile["id"])] = {
            "voice_revision": profile["profile_revision_hash"], "status": str(status),
            "matches": matches, "note": note.strip(), "checked_by": reviewer,
            "checked_at": utc_now_iso(),
        }
        write_json_atomically(self.path, stored)
        return self.for_profiles([profile])[str(profile["id"])]


__all__ = [
    "ACCENT_SOURCES",
    "AccentChecks", "AccentEngine", "AccentSupport", "accent_support", "parse_engines",
    "write_json_atomically",
]
