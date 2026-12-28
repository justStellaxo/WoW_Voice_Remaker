"""Project pronunciation dictionary with longest-match-first replacement and DB/JSON persistence."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import sha256_text, utc_now_iso


@dataclass(frozen=True, slots=True)
class PronunciationEntry:
    """Single pronunciation override rule for speech preparation and QC watch-lists."""

    term: str
    spoken_form: str
    ipa: str | None = None
    locale: str = "enUS"
    case_sensitive: bool = False
    whole_word: bool = True
    watchlist: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        term = self.term.strip()
        if not term:
            raise ValueError("PronunciationEntry.term must be a non-empty string")
        spoken_form = self.spoken_form.strip()
        if not spoken_form:
            raise ValueError("PronunciationEntry.spoken_form must be a non-empty string")
        locale = self.locale.strip()
        if not locale:
            raise ValueError("PronunciationEntry.locale must be a non-empty string")
        ipa = self.ipa.strip() if isinstance(self.ipa, str) and self.ipa.strip() else None
        object.__setattr__(self, "term", term)
        object.__setattr__(self, "spoken_form", spoken_form)
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "ipa", ipa)
        object.__setattr__(self, "case_sensitive", bool(self.case_sensitive))
        object.__setattr__(self, "whole_word", bool(self.whole_word))
        object.__setattr__(self, "watchlist", bool(self.watchlist))
        object.__setattr__(self, "notes", self.notes.strip())

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "term": self.term,
            "spoken_form": self.spoken_form,
            "ipa": self.ipa,
            "locale": self.locale,
            "case_sensitive": self.case_sensitive,
            "whole_word": self.whole_word,
            "watchlist": self.watchlist,
            "notes": self.notes,
        }
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PronunciationEntry:
        term = raw.get("term")
        if not isinstance(term, str) or not term.strip():
            raise ValueError("Pronunciation entry missing non-empty 'term'")

        spoken_raw = raw.get("spoken_form", raw.get("replacement"))
        if not isinstance(spoken_raw, str) or not spoken_raw.strip():
            raise ValueError(
                f"Pronunciation entry for {term!r} missing non-empty 'spoken_form'"
            )

        ipa_raw = raw.get("ipa")
        if ipa_raw is not None and not isinstance(ipa_raw, str):
            raise ValueError(f"Pronunciation entry for {term!r}: 'ipa' must be a string or null")

        locale_raw = raw.get("locale", "enUS")
        if not isinstance(locale_raw, str) or not locale_raw.strip():
            raise ValueError(f"Pronunciation entry for {term!r}: 'locale' must be a non-empty str")

        case_sensitive = raw.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise ValueError(
                f"Pronunciation entry for {term!r}: 'case_sensitive' must be a boolean"
            )

        whole_word = raw.get("whole_word", True)
        if not isinstance(whole_word, bool):
            raise ValueError(f"Pronunciation entry for {term!r}: 'whole_word' must be a boolean")

        watchlist = raw.get("watchlist", True)
        if not isinstance(watchlist, bool):
            raise ValueError(f"Pronunciation entry for {term!r}: 'watchlist' must be a boolean")

        notes_raw = raw.get("notes", "")
        if notes_raw is None:
            notes_raw = ""
        if not isinstance(notes_raw, str):
            raise ValueError(f"Pronunciation entry for {term!r}: 'notes' must be a string")

        return cls(
            term=term,
            spoken_form=spoken_raw,
            ipa=ipa_raw,
            locale=locale_raw,
            case_sensitive=case_sensitive,
            whole_word=whole_word,
            watchlist=watchlist,
            notes=notes_raw,
        )


def _entry_key(term: str, locale: str, case_sensitive: bool) -> tuple[str, str]:
    return (locale, term if case_sensitive else term.lower())


def _build_entry_pattern(entry: PronunciationEntry) -> str:
    escaped = re.escape(entry.term)
    body = f"(?-i:{escaped})" if entry.case_sensitive else f"(?i:{escaped})"
    if not entry.whole_word:
        return body
    prefix = r"(?<!\w)" if re.match(r"\w", entry.term[0]) else ""
    suffix = r"(?!\w)" if re.match(r"\w", entry.term[-1]) else ""
    return f"{prefix}{body}{suffix}"


class PronunciationDictionary:
    """In-memory, JSON-serializable, and SQLite-backed pronunciation substitution dictionary."""

    def __init__(self, entries: Iterable[PronunciationEntry] = ()) -> None:
        self._entries: dict[tuple[str, str], PronunciationEntry] = {}
        self._compiled_cache: dict[
            str,
            tuple[
                re.Pattern[str] | None,
                dict[str, PronunciationEntry],
                dict[str, PronunciationEntry],
            ],
        ] = {}
        for entry in entries:
            self.add(entry)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[PronunciationEntry]:
        return iter(self.entries)

    @property
    def entries(self) -> tuple[PronunciationEntry, ...]:
        """Return entries in deterministic longest-match-first order."""
        return tuple(
            sorted(
                self._entries.values(),
                key=lambda e: (
                    e.locale,
                    -len(e.term),
                    0 if e.case_sensitive else 1,
                    e.term.lower(),
                ),
            )
        )

    def add(self, entry: PronunciationEntry) -> None:
        """Add or replace a pronunciation entry."""
        key = _entry_key(entry.term, entry.locale, entry.case_sensitive)
        self._entries[key] = entry
        self._compiled_cache.pop(entry.locale, None)

    def remove(self, term: str, *, locale: str = "enUS") -> bool:
        """Remove a pronunciation entry matching term and locale."""
        stripped = term.strip()
        removed = False
        for key in list(self._entries):
            entry = self._entries[key]
            if entry.locale != locale:
                continue
            if entry.term == stripped or (
                not entry.case_sensitive and entry.term.lower() == stripped.lower()
            ):
                del self._entries[key]
                removed = True
        if removed:
            self._compiled_cache.pop(locale, None)
        return removed

    def get(self, term: str, *, locale: str = "enUS") -> PronunciationEntry | None:
        """Look up an entry by term and locale (exact match first, then case-insensitive)."""
        stripped = term.strip()
        exact = self._entries.get((locale, stripped))
        if exact is not None:
            return exact
        lowered = stripped.lower()
        for entry in self._entries.values():
            if (
                entry.locale == locale
                and not entry.case_sensitive
                and entry.term.lower() == lowered
            ):
                return entry
        return None

    def for_locale(self, locale: str) -> PronunciationDictionary:
        """Return a sub-dictionary containing only entries for the requested locale."""
        return PronunciationDictionary(e for e in self._entries.values() if e.locale == locale)

    def watchlist_terms(self, *, locale: str | None = None) -> tuple[str, ...]:
        """Return sorted watch-list terms for automated ASR pronunciation QC."""
        terms = [
            e.term
            for e in self._entries.values()
            if e.watchlist and (locale is None or e.locale == locale)
        ]
        return tuple(sorted(set(terms), key=lambda t: (-len(t), t.lower())))

    def _compile_for_locale(
        self, locale: str
    ) -> tuple[
        re.Pattern[str] | None,
        dict[str, PronunciationEntry],
        dict[str, PronunciationEntry],
    ]:
        cached = self._compiled_cache.get(locale)
        if cached is not None:
            return cached

        locale_entries = [e for e in self._entries.values() if e.locale == locale]
        if not locale_entries:
            result = (None, {}, {})
            self._compiled_cache[locale] = result
            return result

        # Sort strictly longest-match-first, with case-sensitive ahead of case-insensitive ties
        ordered = sorted(
            locale_entries,
            key=lambda e: (-len(e.term), 0 if e.case_sensitive else 1, e.term.lower()),
        )
        cs_map: dict[str, PronunciationEntry] = {}
        ci_map: dict[str, PronunciationEntry] = {}
        parts: list[str] = []
        for entry in ordered:
            parts.append(_build_entry_pattern(entry))
            if entry.case_sensitive:
                cs_map[entry.term] = entry
            else:
                ci_map.setdefault(entry.term.lower(), entry)

        compiled = re.compile("|".join(parts))
        result = (compiled, cs_map, ci_map)
        self._compiled_cache[locale] = result
        return result

    def apply(
        self,
        text: str,
        *,
        locale: str = "enUS",
    ) -> tuple[str, tuple[dict[str, Any], ...]]:
        """Apply longest-match-first substitutions in a single pass with boundary protection."""
        if not text:
            return text, ()

        pattern, cs_map, ci_map = self._compile_for_locale(locale)
        if pattern is None:
            return text, ()

        logs: list[dict[str, Any]] = []

        def _replace(match: re.Match[str]) -> str:
            matched = match.group(0)
            entry = cs_map.get(matched) or ci_map.get(matched.lower())
            if entry is None:
                return matched
            replacement = entry.spoken_form
            logs.append(
                {
                    "stage": 4,
                    "rule_id": f"pronunciation:{entry.term}",
                    "before": matched,
                    "after": replacement,
                }
            )
            return replacement

        updated = pattern.sub(_replace, text)
        return updated, tuple(logs)

    def to_json_data(self) -> dict[str, Any]:
        """Serialize dictionary to a deterministic JSON-compatible structure."""
        return {
            "schema_version": "1.0",
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def to_json_file(self, path: Path | str) -> Path:
        """Export pronunciation dictionary to a UTF-8 JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_json_data(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_json_data(cls, payload: Any) -> PronunciationDictionary:
        """Build a PronunciationDictionary from parsed JSON object or list."""
        if isinstance(payload, dict):
            raw_entries = payload.get("entries", payload.get("pronunciations"))
            if not isinstance(raw_entries, list):
                raise ValueError(
                    "Pronunciation JSON object must contain an 'entries' or 'pronunciations' list"
                )
        elif isinstance(payload, list):
            raw_entries = payload
        else:
            raise ValueError("Pronunciation JSON payload must be a JSON object or list")

        entries: list[PronunciationEntry] = []
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, Mapping):
                raise ValueError(f"Pronunciation entry at index {idx} must be a JSON object")
            entries.append(PronunciationEntry.from_dict(item))
        return cls(entries)

    @classmethod
    def from_json_file(cls, path: Path | str) -> PronunciationDictionary:
        """Import pronunciation entries from a UTF-8 JSON file."""
        file_path = Path(path).expanduser()
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.from_json_data(payload)

    @classmethod
    def load_from_db(
        cls,
        db: ProjectDatabase,
        project_id: str,
        *,
        locale: str | None = None,
    ) -> PronunciationDictionary:
        """Load pronunciation entries from the SQLite `pronunciation_entry` table."""
        if locale is not None:
            rows = db.fetchall(
                """
                SELECT term, spoken_form, ipa, locale, case_sensitive, whole_word, watchlist, notes
                FROM pronunciation_entry
                WHERE project_id = ? AND locale = ?
                ORDER BY LENGTH(term) DESC, term ASC
                """,
                (project_id, locale),
            )
        else:
            rows = db.fetchall(
                """
                SELECT term, spoken_form, ipa, locale, case_sensitive, whole_word, watchlist, notes
                FROM pronunciation_entry
                WHERE project_id = ?
                ORDER BY locale ASC, LENGTH(term) DESC, term ASC
                """,
                (project_id,),
            )

        entries = [
            PronunciationEntry(
                term=str(row["term"]),
                spoken_form=str(row["spoken_form"]),
                ipa=str(row["ipa"]) if row["ipa"] is not None else None,
                locale=str(row["locale"]),
                case_sensitive=bool(row["case_sensitive"]),
                whole_word=bool(row["whole_word"]),
                watchlist=bool(row["watchlist"]),
                notes=str(row["notes"] or ""),
            )
            for row in rows
        ]
        return cls(entries)

    def save_to_db(self, db: ProjectDatabase, project_id: str) -> int:
        """Upsert all dictionary entries into the SQLite `pronunciation_entry` table."""
        now = utc_now_iso()
        saved = 0
        with db.transaction():
            for entry in self.entries:
                entry_id = f"pron-{sha256_text(f'{project_id}|{entry.locale}|{entry.term}')[:16]}"
                db.execute(
                    """
                    INSERT INTO pronunciation_entry (
                        id, project_id, locale, term, spoken_form, ipa,
                        case_sensitive, whole_word, watchlist, notes,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, locale, term) DO UPDATE SET
                        spoken_form = excluded.spoken_form,
                        ipa = excluded.ipa,
                        case_sensitive = excluded.case_sensitive,
                        whole_word = excluded.whole_word,
                        watchlist = excluded.watchlist,
                        notes = excluded.notes,
                        updated_at = excluded.updated_at
                    """,
                    (
                        entry_id,
                        project_id,
                        entry.locale,
                        entry.term,
                        entry.spoken_form,
                        entry.ipa,
                        1 if entry.case_sensitive else 0,
                        1 if entry.whole_word else 0,
                        1 if entry.watchlist else 0,
                        entry.notes,
                        now,
                        now,
                    ),
                )
                saved += 1
        return saved


__all__ = ["PronunciationDictionary", "PronunciationEntry"]
