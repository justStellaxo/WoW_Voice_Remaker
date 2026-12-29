"""Deterministic 6-stage text normalization pipeline and DB preparation service."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    DeliveryPlan,
    DynamicVarPolicy,
    canonical_json,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.text.pronunciation import PronunciationDictionary
from wow_voice_remaker.text.wow_tokens import (
    NeutralSubstitutions,
    analyze_tokens,
    drop_stage_directions,
    resolve_dynamic_tokens,
    strip_presentation_markup,
    unresolved_spoken_fields,
    uses_english_rules,
)

RULESET_VERSION: str = "det-v1.5"

# ---------------------------------------------------------------------------
# Stage 3: Whitespace and punctuation normalization patterns
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"[\s\u00a0]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_EXCLAIM_RE = re.compile(r"!{2,}")
_MULTI_QUESTION_RE = re.compile(r"\?{2,}")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")
_MISSING_SPACE_AFTER_SENT_RE = re.compile(r"([A-Za-z][.!?])([A-Z])")
_MISSING_SPACE_AFTER_COMMA_RE = re.compile(r"([A-Za-z],)([A-Za-z])")

# ---------------------------------------------------------------------------
# Stage 5: Currency, item counts, Roman numeral ranks, numbers, abbreviations
# ---------------------------------------------------------------------------

_CURRENCY_RE = re.compile(
    r"(?<!\w)"
    r"(?:"
    r"(?P<g>\d+(?:,\d{3})*)g(?:\s*(?P<gs>\d+(?:,\d{3})*)s)?(?:\s*(?P<gc>\d+(?:,\d{3})*)c)?"
    r"|(?P<s>\d+(?:,\d{3})*)s(?:\s*(?P<sc>\d+(?:,\d{3})*)c)?"
    r"|(?P<c>\d+(?:,\d{3})*)c"
    r")"
    r"(?!\w)",
    re.IGNORECASE,
)

_ITEM_COUNT_PREFIX_RE = re.compile(r"(?<!\w)[xX×](\d+)(?!\w)")
_ITEM_COUNT_SUFFIX_RE = re.compile(r"(?<!\w)(\d+)[xX×](?!\w)")
_PERCENT_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)%(?!\w)")
_HASH_NUM_RE = re.compile(r"(?<!\w)#(\d+)(?!\w)")
_NUM_RANGE_RE = re.compile(r"(?<!\w)(\d+)-(\d+)(?!\w)")

# Words where even Roman "I" (1) is unambiguous as a designation/rank
_ROMAN_ALLOW_SINGLE_I_PREFIXES: frozenset[str] = frozenset(
    {
        "tier",
        "rank",
        "mark",
        "act",
        "chapter",
        "part",
        "book",
        "volume",
        "phase",
        "stage",
        "level",
        "grade",
        "tome",
        "seal",
        "circle",
    }
)

# All rank/designation words that may precede Roman numerals (II..XXXIX or V/X; I only if above)
_ROMAN_PREFIX_WORDS: tuple[str, ...] = (
    "Tier",
    "Order",
    "Rank",
    "Mark",
    "Act",
    "Chapter",
    "Part",
    "Book",
    "Volume",
    "Phase",
    "Stage",
    "Level",
    "Grade",
    "Tome",
    "Seal",
    "Circle",
    "Legion",
    "Regiment",
    "Battalion",
    "Company",
    "Cohort",
    "Division",
    "Ward",
    "Watch",
    "King",
    "Queen",
    "Emperor",
    "Empress",
    "Lord",
    "Lady",
    "Duke",
    "Prince",
    "Princess",
    "Marshal",
)

_ROMAN_RANK_RE = re.compile(
    r"\b(?P<prefix>(?i:"
    + "|".join(re.escape(w) for w in _ROMAN_PREFIX_WORDS)
    + r"))\s+"
    r"(?P<roman>(?=[IVXL])(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\b"
)

_ROMAN_VALUES: dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}

# Abbreviations: (token_without_dot, expansion, case_sensitive)
_ABBREVIATIONS: tuple[tuple[str, str, bool], ...] = (
    ("Capt", "Captain", False),
    ("Lt", "Lieutenant", False),
    ("Sgt", "Sergeant", False),
    ("Arch", "Archivist", True),
    ("Cmdr", "Commander", False),
    ("Gen", "General", True),
    ("Col", "Colonel", True),
    ("Maj", "Major", True),
    ("Cpl", "Corporal", False),
    ("Pvt", "Private", False),
    ("Adm", "Admiral", False),
    ("Prof", "Professor", False),
    ("Dr", "Doctor", False),
    ("St", "Saint", True),
    ("Mt", "Mount", True),
    ("Ft", "Fort", True),
    ("vs", "versus", False),
    ("etc", "et cetera", False),
)

_ABBREV_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (
        abbr.lower(),
        expansion,
        re.compile(
            rf"(?<!\w){re.escape(abbr)}\.",
            0 if case_sensitive else re.IGNORECASE,
        ),
    )
    for abbr, expansion, case_sensitive in _ABBREVIATIONS
)

_NUMBER_ABBREV_RE = re.compile(r"(?<!\w)No\.\s*(\d+)(?!\w)")

# Abbreviations that must not trigger a sentence split if they survived into Stage 6
_NON_TERMINAL_ABBREVS: frozenset[str] = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "st.",
        "prof.",
        "capt.",
        "lt.",
        "sgt.",
        "arch.",
        "cmdr.",
        "gen.",
        "col.",
        "maj.",
        "cpl.",
        "pvt.",
        "mt.",
        "ft.",
        "no.",
        "vs.",
    }
)


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Output of the deterministic 6-stage text preparation pipeline."""

    spoken_text: str
    spoken_text_sha256: str
    chunks: tuple[str, ...]
    dynamic_var_status: str
    unsupported_tokens: tuple[str, ...]
    transformation_log: tuple[dict[str, Any], ...]
    variants: dict[str, str]
    ruleset_version: str = RULESET_VERSION
    variant_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spoken_text": self.spoken_text,
            "spoken_text_sha256": self.spoken_text_sha256,
            "chunks": list(self.chunks),
            "dynamic_var_status": self.dynamic_var_status,
            "unsupported_tokens": list(self.unsupported_tokens),
            "transformation_log": list(self.transformation_log),
            "variants": dict(self.variants),
            "ruleset_version": self.ruleset_version,
            "variant_metadata": dict(self.variant_metadata),
        }


@dataclass(frozen=True, slots=True)
class PreparedRevision:
    """Persisted `utterance_revision` metadata paired with its NormalizationResult."""

    revision_id: str
    utterance_id: str
    revision_number: int
    approval_status: str
    result: NormalizationResult
    created_at: str


def _roman_to_int(roman: str) -> int:
    total = 0
    prev = 0
    for ch in reversed(roman):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total


def _normalize_whitespace_and_punctuation(text: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Stage 3b: Normalize quotes, whitespace, and punctuation spacing deterministically."""
    logs: list[dict[str, Any]] = []
    current = text

    # Normalize curly quotes / apostrophes
    normalized_quotes = (
        current.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    if normalized_quotes != current:
        logs.append(
            {
                "stage": 3,
                "rule_id": "normalize_quotes",
                "before": current,
                "after": normalized_quotes,
            }
        )
        current = normalized_quotes

    # Collapse whitespace (spaces, tabs, newlines) into single spaces
    collapsed = _WHITESPACE_RE.sub(" ", current).strip()
    if collapsed != current:
        logs.append(
            {
                "stage": 3,
                "rule_id": "normalize_whitespace",
                "before": current,
                "after": collapsed,
            }
        )
        current = collapsed

    # Clean repeated punctuation and stray spaces before punctuation
    punct = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", current)
    punct = _MULTI_EXCLAIM_RE.sub("!", punct)
    punct = _MULTI_QUESTION_RE.sub("?", punct)
    punct = _LONG_ELLIPSIS_RE.sub("...", punct)
    punct = _MISSING_SPACE_AFTER_SENT_RE.sub(r"\1 \2", punct)
    punct = _MISSING_SPACE_AFTER_COMMA_RE.sub(r"\1 \2", punct)
    punct = _WHITESPACE_RE.sub(" ", punct).strip()
    if punct != current:
        logs.append(
            {
                "stage": 3,
                "rule_id": "normalize_punctuation",
                "before": current,
                "after": punct,
            }
        )
        current = punct

    return current, tuple(logs)


def _format_currency(gold: str | None, silver: str | None, copper: str | None) -> str:
    parts: list[str] = []
    if gold is not None:
        parts.append(f"{gold} gold")
    if silver is not None:
        parts.append(f"{silver} silver")
    if copper is not None:
        parts.append(f"{copper} copper")
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{parts[0]}, {parts[1]}, and {parts[2]}"


def _normalize_numbers_and_abbreviations(text: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Stage 5: Normalize currencies, item counts, Roman ranks, numbers, and abbreviations."""
    if not text:
        return text, ()

    logs: list[dict[str, Any]] = []
    current = text

    # 5a. WoW currencies (12g 45s 8c -> 12 gold, 45 silver, and 8 copper)
    def _replace_currency(match: re.Match[str]) -> str:
        gold = match.group("g")
        silver = match.group("gs") or match.group("s")
        copper = match.group("gc") or match.group("sc") or match.group("c")
        spoken = _format_currency(gold, silver, copper)
        logs.append(
            {
                "stage": 5,
                "rule_id": "currency_gsc",
                "before": match.group(0),
                "after": spoken,
            }
        )
        return spoken

    current = _CURRENCY_RE.sub(_replace_currency, current)

    # 5b. Item counts (x5 -> 5, ×12 -> 12, 5x -> 5)
    def _replace_item_count(match: re.Match[str]) -> str:
        count = match.group(1)
        logs.append(
            {
                "stage": 5,
                "rule_id": "item_count",
                "before": match.group(0),
                "after": count,
            }
        )
        return count

    current = _ITEM_COUNT_PREFIX_RE.sub(_replace_item_count, current)
    current = _ITEM_COUNT_SUFFIX_RE.sub(_replace_item_count, current)

    # 5c. Ranks / Roman numerals (Tier III -> Tier 3, Order IV -> Order 4)
    def _replace_roman_rank(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        roman = match.group("roman")
        if not roman:
            return match.group(0)
        if roman == "I" and prefix.lower() not in _ROMAN_ALLOW_SINGLE_I_PREFIXES:
            return match.group(0)
        number = _roman_to_int(roman)
        replacement = f"{prefix} {number}"
        logs.append(
            {
                "stage": 5,
                "rule_id": "roman_rank",
                "before": match.group(0),
                "after": replacement,
            }
        )
        return replacement

    current = _ROMAN_RANK_RE.sub(_replace_roman_rank, current)

    # 5d. Numbered designations (#5 -> number 5, No. 4 -> Number 4, 3-5 -> 3 to 5, 50% -> 50 pct)
    def _replace_num_abbrev(match: re.Match[str]) -> str:
        replacement = f"Number {match.group(1)}"
        logs.append(
            {
                "stage": 5,
                "rule_id": "abbrev_no",
                "before": match.group(0),
                "after": replacement,
            }
        )
        return replacement

    current = _NUMBER_ABBREV_RE.sub(_replace_num_abbrev, current)

    def _replace_hash_num(match: re.Match[str]) -> str:
        replacement = f"number {match.group(1)}"
        logs.append(
            {
                "stage": 5,
                "rule_id": "number_hash",
                "before": match.group(0),
                "after": replacement,
            }
        )
        return replacement

    current = _HASH_NUM_RE.sub(_replace_hash_num, current)

    def _replace_percent(match: re.Match[str]) -> str:
        replacement = f"{match.group(1)} percent"
        logs.append(
            {
                "stage": 5,
                "rule_id": "number_percent",
                "before": match.group(0),
                "after": replacement,
            }
        )
        return replacement

    current = _PERCENT_RE.sub(_replace_percent, current)

    def _replace_range(match: re.Match[str]) -> str:
        replacement = f"{match.group(1)} to {match.group(2)}"
        logs.append(
            {
                "stage": 5,
                "rule_id": "number_range",
                "before": match.group(0),
                "after": replacement,
            }
        )
        return replacement

    current = _NUM_RANGE_RE.sub(_replace_range, current)

    # 5e. Abbreviations (Capt. -> Captain, Lt. -> Lieutenant, Sgt. -> Sergeant, Arch. -> Archivist)
    for abbr_key, expansion, pattern in _ABBREV_PATTERNS:

        def _make_replacer(key: str, exp: str) -> Any:
            def _repl(match: re.Match[str]) -> str:
                raw = match.group(0)
                if raw[0].islower() and exp[0].isupper():
                    chosen = exp[0].lower() + exp[1:]
                elif raw[0].isupper() and exp[0].islower():
                    chosen = exp[0].upper() + exp[1:]
                else:
                    chosen = exp
                logs.append(
                    {
                        "stage": 5,
                        "rule_id": f"abbrev_{key}",
                        "before": raw,
                        "after": chosen,
                    }
                )
                return chosen

            return _repl

        current = pattern.sub(_make_replacer(abbr_key, expansion), current)

    return current, tuple(logs)


# ---------------------------------------------------------------------------
# Stage 6: Safe deterministic sentence-boundary splitting
# ---------------------------------------------------------------------------


def _split_atomic_sentences(text: str, *, respect_quotes: bool = True) -> list[str]:
    """Split text into sentence units at terminal punctuation without splitting abbreviations."""
    sentences: list[str] = []
    n = len(text)
    start = 0
    in_double_quote = False
    idx = 0

    while idx < n:
        ch = text[idx]
        if ch == '"':
            in_double_quote = not in_double_quote
            idx += 1
            continue

        if ch in ".!?" and (not respect_quotes or not in_double_quote):
            # Advance across contiguous terminal punctuation (e.g., "...", "?!")
            end = idx
            while end + 1 < n and text[end + 1] in ".!?":
                end += 1

            # Skip decimal numbers like 3.5
            if (
                ch == "."
                and end == idx
                and idx > 0
                and idx + 1 < n
                and text[idx - 1].isdigit()
                and text[idx + 1].isdigit()
            ):
                idx += 1
                continue

            # Skip known abbreviations (e.g., Mr., Dr., St.)
            if ch == "." and end == idx:
                word_start = idx
                while word_start > start and text[word_start - 1].isalpha():
                    word_start -= 1
                token_lower = text[word_start : idx + 1].lower()
                if token_lower in _NON_TERMINAL_ABBREVS:
                    idx += 1
                    continue

            # Include closing quotation marks or brackets attached to the sentence
            close_end = end + 1
            while close_end < n and text[close_end] in "\"')]}":
                if text[close_end] == '"':
                    in_double_quote = not in_double_quote
                close_end += 1

            # Split only if at end of string or followed by whitespace
            if close_end == n or text[close_end].isspace():
                segment = text[start:close_end].strip()
                if segment:
                    sentences.append(segment)
                while close_end < n and text[close_end].isspace():
                    close_end += 1
                start = close_end
                idx = close_end
                continue

        idx += 1

    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences


def _split_at_clause_boundaries(segment: str) -> list[str]:
    """Split an overlong sentence at clause punctuation (; : , —) while keeping punctuation."""
    parts = re.split(r"(?<=[;:,])\s+|(?<=\s—)\s+", segment)
    return [p.strip() for p in parts if p.strip()]


def _split_at_word_boundaries(segment: str, max_chars: int) -> list[str]:
    """Pack words into chunks <= max_chars without ever splitting mid-word."""
    words = segment.split()
    if not words:
        return []
    chunks: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = word
    chunks.append(current)
    return chunks


def _pack_units(units: Sequence[str], max_chars: int) -> list[str]:
    packed: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current} {unit}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            packed.append(current)
            current = unit
    if current:
        packed.append(current)
    return packed


def _split_overlong_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    # 1. If a long quoted span kept inner sentences together, allow splitting inside quotes
    inner_sentences = _split_atomic_sentences(sentence, respect_quotes=False)
    if len(inner_sentences) > 1:
        pieces: list[str] = []
        for item in inner_sentences:
            pieces.extend(_split_overlong_sentence(item, max_chars))
        return _pack_units(pieces, max_chars)

    # 2. Try splitting on clause punctuation (; : ,)
    clauses = _split_at_clause_boundaries(sentence)
    if len(clauses) > 1:
        pieces = []
        for clause in clauses:
            if len(clause) <= max_chars:
                pieces.append(clause)
            else:
                pieces.extend(_split_at_word_boundaries(clause, max_chars))
        return _pack_units(pieces, max_chars)

    # 3. Fallback to strict word-boundary packing (never splits inside a word)
    return _split_at_word_boundaries(sentence, max_chars)


def split_sentences(text: str, max_chars: int = 280) -> tuple[str, ...]:
    """Split text deterministically into chunks up to `max_chars` at safe sentence boundaries."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be > 0, got {max_chars}")
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return ()
    if len(cleaned) <= max_chars:
        return (cleaned,)

    sentences = _split_atomic_sentences(cleaned, respect_quotes=True)
    expanded: list[str] = []
    for sentence in sentences:
        expanded.extend(_split_overlong_sentence(sentence, max_chars))

    return tuple(_pack_units(expanded, max_chars))


class TextNormalizer:
    """Deterministic 6-stage speech text normalizer (always runs before any optional LLM)."""

    def __init__(
        self,
        *,
        pronunciation_dict: PronunciationDictionary | None = None,
        policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
        neutral_substitutions: NeutralSubstitutions | None = None,
        max_chunk_chars: int = 280,
        ruleset_version: str = RULESET_VERSION,
    ) -> None:
        if not isinstance(policy, DynamicVarPolicy):
            policy = DynamicVarPolicy(policy)
        if max_chunk_chars <= 0:
            raise ValueError(f"max_chunk_chars must be > 0, got {max_chunk_chars}")
        self.pronunciation_dict = (
            pronunciation_dict if pronunciation_dict is not None else PronunciationDictionary()
        )
        self.policy = policy
        self.neutral_substitutions = neutral_substitutions
        self.max_chunk_chars = max_chunk_chars
        self.ruleset_version = ruleset_version

    def _run_stages_3_to_5(
        self,
        text: str,
        *,
        locale: str,
        pron_dict: PronunciationDictionary,
        collect_logs: bool,
    ) -> tuple[str, list[dict[str, Any]]]:
        logs: list[dict[str, Any]] = []

        # Stage 3: Strip presentation-only markup & normalize whitespace/punctuation
        stripped, s3a_logs = strip_presentation_markup(text)
        acted, direction_logs = drop_stage_directions(stripped)
        cleaned, s3b_logs = _normalize_whitespace_and_punctuation(acted)
        if collect_logs:
            logs.extend(s3a_logs)
            logs.extend(direction_logs)
            logs.extend(s3b_logs)

        # Stage 4: Apply project pronunciation dictionary
        pronounced, s4_logs = pron_dict.apply(cleaned, locale=locale)
        if collect_logs:
            logs.extend(s4_logs)

        # Stage 5: Normalize numbers, currencies, item counts, Roman ranks, abbreviations
        if not uses_english_rules(locale):
            return pronounced, logs
        spoken, s5_logs = _normalize_numbers_and_abbreviations(pronounced)
        if collect_logs:
            logs.extend(s5_logs)

        return spoken, logs

    def normalize(
        self,
        source_text: str,
        *,
        locale: str = "enUS",
        policy: DynamicVarPolicy | None = None,
        pronunciation_dict: PronunciationDictionary | None = None,
        max_chunk_chars: int | None = None,
    ) -> NormalizationResult:
        """Execute all 6 deterministic normalization stages without mutating source text."""
        effective_policy = policy if policy is not None else self.policy
        if not isinstance(effective_policy, DynamicVarPolicy):
            effective_policy = DynamicVarPolicy(effective_policy)
        effective_dict = (
            pronunciation_dict if pronunciation_dict is not None else self.pronunciation_dict
        )
        effective_max_chars = (
            max_chunk_chars if max_chunk_chars is not None else self.max_chunk_chars
        )

        logs: list[dict[str, Any]] = []

        # Stage 1: Parse WoW variables & formatting tokens
        analysis = analyze_tokens(source_text)
        if analysis.found_tokens:
            summary = f"found={len(analysis.found_tokens)} dynamic={analysis.has_dynamic_vars}"
            logs.append(
                {
                    "stage": 1,
                    "rule_id": "parse_wow_tokens",
                    "before": source_text,
                    "after": summary,
                }
            )

        # Stage 2: Resolve conditional / dynamic forms per DynamicVarPolicy
        dyn_res = resolve_dynamic_tokens(
            source_text,
            analysis,
            policy=effective_policy,
            neutral_substitutions=self.neutral_substitutions,
            locale=locale,
        )
        logs.extend(dyn_res.transformations)

        # Stages 3, 4, 5 on primary text
        spoken_text, s35_logs = self._run_stages_3_to_5(
            dyn_res.text,
            locale=locale,
            pron_dict=effective_dict,
            collect_logs=True,
        )
        logs.extend(s35_logs)

        # Stages 3, 4, 5 on any finite expanded variants (e.g., sex=male, sex=female)
        normalized_variants: dict[str, str] = {}
        for variant_key, raw_variant_text in dyn_res.variants.items():
            variant_spoken, _ = self._run_stages_3_to_5(
                raw_variant_text,
                locale=locale,
                pron_dict=effective_dict,
                collect_logs=False,
            )
            normalized_variants[variant_key] = variant_spoken

        # Stage 6: Safe sentence-boundary splitting
        chunks = split_sentences(spoken_text, max_chars=effective_max_chars)
        if len(chunks) > 1:
            logs.append(
                {
                    "stage": 6,
                    "rule_id": "sentence_split",
                    "before": spoken_text,
                    "after": f"{len(chunks)} chunks (max_chars={effective_max_chars})",
                }
            )

        variant_meta = dict(dyn_res.variant_metadata)
        if normalized_variants and variant_meta.get("has_neutral_fallback"):
            variant_meta["neutral_fallback_text"] = spoken_text

        status = dyn_res.dynamic_var_status
        unresolved = list(analysis.unsupported_tokens)
        if status != "excluded_dynamic":
            # A dictionary entry or custom neutral substitution can introduce
            # fields after the initial variable replacement has finished.
            for field_name in unresolved_spoken_fields(spoken_text, *normalized_variants.values()):
                if field_name not in unresolved:
                    unresolved.append(field_name)
                    logs.append({
                        "stage": 5, "rule_id": "unresolved_spoken_field",
                        "unsupported_token": field_name,
                    })
            if unresolved:
                status = "unsupported_dynamic"

        return NormalizationResult(
            spoken_text=spoken_text,
            spoken_text_sha256=sha256_text(spoken_text),
            chunks=chunks,
            dynamic_var_status=status,
            unsupported_tokens=tuple(unresolved),
            transformation_log=tuple(logs),
            variants=normalized_variants,
            ruleset_version=self.ruleset_version,
            variant_metadata=variant_meta,
        )


def normalize_text(
    source_text: str,
    *,
    locale: str = "enUS",
    policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
    pronunciation_dict: PronunciationDictionary | None = None,
    neutral_substitutions: NeutralSubstitutions | None = None,
    max_chunk_chars: int = 280,
) -> NormalizationResult:
    """Convenience function to run the 6-stage deterministic normalizer on a single string."""
    normalizer = TextNormalizer(
        pronunciation_dict=pronunciation_dict,
        policy=policy,
        neutral_substitutions=neutral_substitutions,
        max_chunk_chars=max_chunk_chars,
    )
    return normalizer.normalize(source_text, locale=locale)


class TextPreparationService:
    """SQLite-backed deterministic text preparation service writing numbered utterance revisions."""

    def __init__(
        self,
        db: ProjectDatabase,
        *,
        normalizer: TextNormalizer | None = None,
        default_policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
        max_chunk_chars: int = 280,
    ) -> None:
        self.db = db
        self._explicit_normalizer = normalizer
        self.default_policy = (
            default_policy
            if isinstance(default_policy, DynamicVarPolicy)
            else DynamicVarPolicy(default_policy)
        )
        self.max_chunk_chars = max_chunk_chars

    def _resolve_normalizer(
        self,
        project_id: str,
        locale: str,
        pronunciation_dict: PronunciationDictionary | None,
    ) -> TextNormalizer:
        if self._explicit_normalizer is not None and pronunciation_dict is None:
            return self._explicit_normalizer
        if pronunciation_dict is None:
            pronunciation_dict = PronunciationDictionary.load_from_db(
                self.db, project_id, locale=locale
            )
        if self._explicit_normalizer is not None:
            return TextNormalizer(
                pronunciation_dict=pronunciation_dict,
                policy=self._explicit_normalizer.policy,
                neutral_substitutions=self._explicit_normalizer.neutral_substitutions,
                max_chunk_chars=self._explicit_normalizer.max_chunk_chars,
                ruleset_version=self._explicit_normalizer.ruleset_version,
            )
        return TextNormalizer(
            pronunciation_dict=pronunciation_dict,
            policy=self.default_policy,
            max_chunk_chars=self.max_chunk_chars,
        )

    def prepare_utterance(
        self,
        utterance_id: str,
        *,
        policy: DynamicVarPolicy | None = None,
        pronunciation_dict: PronunciationDictionary | None = None,
        max_chunk_chars: int | None = None,
        delivery_plan: DeliveryPlan | None = None,
    ) -> PreparedRevision:
        """Normalize a single utterance and persist a new numbered `utterance_revision` row."""
        row = self.db.fetchone(
            """
            SELECT id, project_id, locale, effective_source_text, selected_conflict_id
            FROM effective_utterance
            WHERE id = ?
            """,
            (utterance_id,),
        )
        if row is None:
            raise LookupError(f"Utterance not found: {utterance_id!r}")

        project_id = str(row["project_id"])
        locale = str(row["locale"])
        source_text = str(row["effective_source_text"])

        normalizer = self._resolve_normalizer(project_id, locale, pronunciation_dict)
        result = normalizer.normalize(
            source_text,
            locale=locale,
            policy=policy,
            max_chunk_chars=max_chunk_chars,
        )

        approval_status = (
            ApprovalStatus.NEEDS_REVIEW.value
            if result.unsupported_tokens or not result.spoken_text.strip()
            else ApprovalStatus.DRAFT.value
        )
        plan = delivery_plan or DeliveryPlan()
        created_at = utc_now_iso()
        revision_id = f"rev-{uuid.uuid4().hex[:16]}"

        with self.db.transaction():
            revision_number = self.db.next_revision_number(
                utterance_id, row["selected_conflict_id"]
            )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, llm_model_id, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, confidence, evidence_json, approval_status,
                    reviewed_by, reviewed_at, created_at, source_conflict_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    utterance_id,
                    revision_number,
                    result.spoken_text,
                    result.spoken_text_sha256,
                    result.ruleset_version,
                    None,
                    canonical_json(plan.to_dict()),
                    canonical_json(list(result.transformation_log)),
                    result.dynamic_var_status,
                    None,
                    None,
                    approval_status,
                    None,
                    None,
                    created_at,
                    row["selected_conflict_id"],
                ),
            )

        return PreparedRevision(
            revision_id=revision_id,
            utterance_id=utterance_id,
            revision_number=revision_number,
            approval_status=approval_status,
            result=result,
            created_at=created_at,
        )

    def select_utterances(
        self,
        project_id: str,
        *,
        locale: str | None = None,
        utterance_ids: Sequence[str] | None = None,
    ) -> list[str]:
        """Validate the entire selection before creating revisions or calling a provider."""
        query = "SELECT id FROM utterance WHERE project_id = ?"
        params = [project_id]
        if locale is not None:
            query += " AND locale = ?"
            params.append(locale)
        if utterance_ids is None:
            rows = self.db.fetchall(query + " ORDER BY created_at ASC, id ASC", params)
            return [str(row["id"]) for row in rows]

        selected = list(dict.fromkeys(utterance_ids))
        for start in range(0, len(selected), 900):
            batch = selected[start:start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self.db.fetchall(
                f"{query} AND id IN ({placeholders})", [*params, *batch]
            )
            if len(rows) != len(batch):
                raise KeyError("Utterance not found in the selected project and locale")
        return selected

    def prepare_project(
        self,
        project_id: str,
        *,
        policy: DynamicVarPolicy | None = None,
        locale: str | None = None,
        utterance_ids: Sequence[str] | None = None,
        pronunciation_dict: PronunciationDictionary | None = None,
        max_chunk_chars: int | None = None,
    ) -> list[PreparedRevision]:
        """Prepare all matching utterances in a project and return created revisions."""
        ids = self.select_utterances(project_id, locale=locale, utterance_ids=utterance_ids)
        if ids and pronunciation_dict is None and self._explicit_normalizer is None:
            pronunciation_dict = PronunciationDictionary.load_from_db(
                self.db, project_id, locale=locale
            )
        return [
            self.prepare_utterance(
                utt_id,
                policy=policy,
                pronunciation_dict=pronunciation_dict,
                max_chunk_chars=max_chunk_chars,
            )
            for utt_id in ids
        ]

    def get_latest_revision(self, utterance_id: str) -> dict[str, Any] | None:
        """Return the highest-numbered revision row for an utterance, or None."""
        row = self.db.fetchone(
            """
            SELECT * FROM current_utterance_revision
            WHERE utterance_id = ?
            ORDER BY revision_number DESC
            LIMIT 1
            """,
            (utterance_id,),
        )
        return dict(row) if row is not None else None

    def list_revisions(self, utterance_id: str) -> list[dict[str, Any]]:
        """Return all revisions for an utterance ordered by revision_number ascending."""
        rows = self.db.fetchall(
            """
            SELECT * FROM current_utterance_revision
            WHERE utterance_id = ?
            ORDER BY revision_number ASC
            """,
            (utterance_id,),
        )
        return [dict(r) for r in rows]


__all__ = [
    "RULESET_VERSION",
    "NormalizationResult",
    "PreparedRevision",
    "TextNormalizer",
    "TextPreparationService",
    "normalize_text",
    "split_sentences",
]
