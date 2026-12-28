"""WoW formatting/template token parser and dynamic-variable policy resolver."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from wow_voice_remaker.domain import DynamicVarPolicy

# Presentation / formatting patterns
_TEXTURE_RE = re.compile(r"\|T.*?\|t", re.DOTALL)
_HYPERLINK_RE = re.compile(r"\|H([^|]*)\|h(.*?)\|h", re.DOTALL)
_COLOR_SPAN_RE = re.compile(r"\|c([0-9A-Fa-f]{8})(.*?)(?:\|r|$)", re.DOTALL)
_COLOR_START_RE = re.compile(r"\|c[0-9A-Fa-f]{8}")
_COLOR_RESET_RE = re.compile(r"\|r")
_PIPE_NEWLINE_RE = re.compile(r"\|n")
_ESCAPED_PIPE_RE = re.compile(r"\|\|")

# Supported WoW $ template tokens
_GENDER_COND_RE = re.compile(r"\$[Gg]([^:;$|\r\n]+):([^:;$|\r\n]+);")
_PLAYER_NAME_RE = re.compile(r"\$[Nn]")
_PLAYER_CLASS_RE = re.compile(r"\$[Cc]")
_PLAYER_RACE_RE = re.compile(r"\$[Rr]")
_DOLLAR_BREAK_RE = re.compile(r"\$[Bb]")

# Unsupported / unknown dynamic variable placeholders
_UNSUPPORTED_VAR_RE = re.compile(
    r"\$[Gg][A-Za-z0-9_:-]*;?"
    r"|\$[A-Za-z]"
    r"|(?<!%)%(?:\d+\$)?[sdifuxX](?!\w)"
    r"|(?<!%)%\([A-Za-z_][A-Za-z0-9_]*\)[sdifuxX]"
    r"|<[A-Za-z][A-Za-z0-9_-]{0,31}>"
    r"|\{[A-Za-z_][A-Za-z0-9_-]{0,31}\}"
)

# Combined supported dynamic token pattern for deterministic ordered replacement
_SUPPORTED_DYNAMIC_RE = re.compile(
    r"(?P<gender>\$[Gg](?P<male>[^:;$|\r\n]+):(?P<female>[^:;$|\r\n]+);)"
    r"|(?P<name>\$[Nn])"
    r"|(?P<cls>\$[Cc])"
    r"|(?P<race>\$[Rr])"
)

# Presentation wrapper tags to ignore when checking sentence-initial position
_LEADING_MARKUP_STRIP_RE = re.compile(
    r"(?:\|c[0-9A-Fa-f]{8}|\|r|\|H[^|]*\|h|\|h|\|T.*?\|t)",
    re.DOTALL,
)

DEFAULT_GENDER_NEUTRAL_MAP: Mapping[tuple[str, str], str] = {
    ("brother", "sister"): "comrade",
    ("sir", "madam"): "friend",
    ("sir", "ma'am"): "friend",
    ("lord", "lady"): "traveler",
    ("king", "queen"): "sovereign",
    ("son", "daughter"): "child",
    ("man", "woman"): "traveler",
    ("boy", "girl"): "youth",
    ("lad", "lass"): "traveler",
    ("he", "she"): "they",
    ("him", "her"): "them",
    ("his", "her"): "their",
    ("himself", "herself"): "themself",
}


@dataclass(frozen=True, slots=True)
class ParsedToken:
    """Single parsed WoW formatting or template token with source offsets."""

    kind: str
    raw: str
    start: int
    end: int
    is_dynamic: bool
    is_supported: bool
    payload: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TokenAnalysis:
    """Structured inventory of WoW formatting and dynamic tokens found in source text."""

    found_tokens: tuple[ParsedToken, ...]
    unsupported_tokens: tuple[str, ...]
    has_dynamic_vars: bool
    has_gender_conditional: bool = False

    @property
    def dynamic_tokens(self) -> tuple[ParsedToken, ...]:
        return tuple(tok for tok in self.found_tokens if tok.is_dynamic)

    @property
    def formatting_tokens(self) -> tuple[ParsedToken, ...]:
        return tuple(tok for tok in self.found_tokens if not tok.is_dynamic)


@dataclass(frozen=True, slots=True)
class NeutralSubstitutions:
    """Configurable neutral replacement words for STRICT_NEUTRAL dynamic-variable mode."""

    player_name: str = "adventurer"
    player_class: str = "champion"
    player_race: str = "traveler"
    default_gender_neutral: str = "comrade"
    gender_neutral_map: Mapping[tuple[str, str], str] = field(
        default_factory=lambda: dict(DEFAULT_GENDER_NEUTRAL_MAP)
    )

    def resolve_gender(self, male: str, female: str) -> str:
        key = (male.strip().lower(), female.strip().lower())
        return self.gender_neutral_map.get(key, self.default_gender_neutral)


@dataclass(frozen=True, slots=True)
class DynamicResolutionResult:
    """Result of Stage 2 dynamic-variable resolution under a DynamicVarPolicy."""

    text: str
    dynamic_var_status: str
    variants: dict[str, str]
    variant_metadata: dict[str, Any]
    transformations: tuple[dict[str, Any], ...]


def _mask_span(buf: list[str], start: int, end: int) -> None:
    for idx in range(start, end):
        buf[idx] = " "


def _clean_hyperlink_label(label: str) -> str:
    stripped = _COLOR_START_RE.sub("", label)
    stripped = _COLOR_RESET_RE.sub("", stripped).strip()
    if stripped.startswith("[") and stripped.endswith("]") and len(stripped) >= 2:
        return stripped[1:-1].strip()
    return stripped


def _is_sentence_start(text: str, pos: int) -> bool:
    """Return True if position `pos` begins the utterance or follows sentence-ending punctuation."""
    prefix = text[:pos]
    cleaned = _LEADING_MARKUP_STRIP_RE.sub("", prefix)
    cleaned = _DOLLAR_BREAK_RE.sub(" ", cleaned)
    cleaned = _PIPE_NEWLINE_RE.sub(" ", cleaned)
    cleaned = cleaned.rstrip(" \t\r\n\"'([{")
    if not cleaned:
        return True
    return cleaned[-1] in ".!?"


def _apply_sentence_case(replacement: str, text: str, pos: int) -> str:
    if not replacement:
        return replacement
    if _is_sentence_start(text, pos) and replacement[0].islower():
        return replacement[0].upper() + replacement[1:]
    return replacement


def analyze_tokens(text: str) -> TokenAnalysis:
    """Parse WoW formatting/template tokens and detect unsupported dynamic variables."""
    if not text:
        return TokenAnalysis(
            found_tokens=(),
            unsupported_tokens=(),
            has_dynamic_vars=False,
            has_gender_conditional=False,
        )

    tokens: list[ParsedToken] = []
    scan_buf = list(text)

    # 1. Inline textures: |T...|t (mask entire span; interior is non-spoken asset metadata)
    for match in _TEXTURE_RE.finditer(text):
        tokens.append(
            ParsedToken(
                kind="texture",
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                is_dynamic=False,
                is_supported=True,
            )
        )
        _mask_span(scan_buf, match.start(), match.end())

    # 2. Hyperlinks: |H...|h[Label]|h (mask protocol wrapper, keep label scannable)
    buf_str = "".join(scan_buf)
    for match in _HYPERLINK_RE.finditer(buf_str):
        link_data = match.group(1)
        raw_label = match.group(2)
        clean_label = _clean_hyperlink_label(raw_label)
        tokens.append(
            ParsedToken(
                kind="hyperlink",
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                is_dynamic=False,
                is_supported=True,
                payload={"link": link_data, "label": clean_label},
            )
        )
        label_start, label_end = match.span(2)
        _mask_span(scan_buf, match.start(), label_start)
        _mask_span(scan_buf, label_end, match.end())

    # 3. Color codes: |cAARRGGBB...|r (mask only |cAARRGGBB and |r tags; inner text stays scannable)
    buf_str = "".join(scan_buf)
    for match in _COLOR_SPAN_RE.finditer(buf_str):
        tokens.append(
            ParsedToken(
                kind="color_code",
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                is_dynamic=False,
                is_supported=True,
                payload={"color": match.group(1), "text": match.group(2)},
            )
        )
    for match in _COLOR_START_RE.finditer(buf_str):
        _mask_span(scan_buf, match.start(), match.end())
    for match in _COLOR_RESET_RE.finditer(buf_str):
        _mask_span(scan_buf, match.start(), match.end())

    # 4. Escape newlines: |n
    buf_str = "".join(scan_buf)
    for match in _PIPE_NEWLINE_RE.finditer(buf_str):
        tokens.append(
            ParsedToken(
                kind="line_break",
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                is_dynamic=False,
                is_supported=True,
            )
        )
        _mask_span(scan_buf, match.start(), match.end())

    # 5. Supported $ tokens (gender conditional first so $G...; isn't mistaken for unknown $G)
    buf_str = "".join(scan_buf)
    has_gender = False
    for match in _GENDER_COND_RE.finditer(buf_str):
        has_gender = True
        tokens.append(
            ParsedToken(
                kind="gender_conditional",
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                is_dynamic=True,
                is_supported=True,
                payload={"male": match.group(1), "female": match.group(2)},
            )
        )
        _mask_span(scan_buf, match.start(), match.end())

    for pattern, kind, is_dynamic in (
        (_PLAYER_NAME_RE, "player_name", True),
        (_PLAYER_CLASS_RE, "player_class", True),
        (_PLAYER_RACE_RE, "player_race", True),
        (_DOLLAR_BREAK_RE, "line_break", False),
    ):
        buf_str = "".join(scan_buf)
        for match in pattern.finditer(buf_str):
            tokens.append(
                ParsedToken(
                    kind=kind,
                    raw=match.group(0),
                    start=match.start(),
                    end=match.end(),
                    is_dynamic=is_dynamic,
                    is_supported=True,
                )
            )
            _mask_span(scan_buf, match.start(), match.end())

    # 6. Unsupported / unknown dynamic variables remaining in scan buffer
    buf_str = "".join(scan_buf)
    unsupported_seen: list[str] = []
    unsupported_set: set[str] = set()
    for match in _UNSUPPORTED_VAR_RE.finditer(buf_str):
        raw_tok = match.group(0)
        tokens.append(
            ParsedToken(
                kind="unsupported_var",
                raw=raw_tok,
                start=match.start(),
                end=match.end(),
                is_dynamic=True,
                is_supported=False,
            )
        )
        if raw_tok not in unsupported_set:
            unsupported_set.add(raw_tok)
            unsupported_seen.append(raw_tok)
        _mask_span(scan_buf, match.start(), match.end())

    tokens.sort(key=lambda tok: (tok.start, tok.end, tok.kind))
    has_dynamic = any(tok.is_dynamic for tok in tokens)

    return TokenAnalysis(
        found_tokens=tuple(tokens),
        unsupported_tokens=tuple(unsupported_seen),
        has_dynamic_vars=has_dynamic,
        has_gender_conditional=has_gender,
    )


def _substitute_supported_dynamic(
    text: str,
    *,
    substitutions: NeutralSubstitutions,
    gender_branch: str | None = None,
    record_logs: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Replace supported dynamic tokens in non-texture spans using neutral or branch forms."""
    logs: list[dict[str, Any]] = []

    # Protect |T...|t spans so their contents are never rewritten during Stage 2
    texture_spans = [(m.start(), m.end()) for m in _TEXTURE_RE.finditer(text)]

    def _inside_texture(pos: int) -> bool:
        return any(start <= pos < end for start, end in texture_spans)

    def _replace(match: re.Match[str]) -> str:
        if _inside_texture(match.start()):
            return match.group(0)

        raw = match.group(0)
        if match.group("gender") is not None:
            male = match.group("male")
            female = match.group("female")
            if gender_branch == "male":
                chosen = male
                rule_id = "wow_token_gender_male"
            elif gender_branch == "female":
                chosen = female
                rule_id = "wow_token_gender_female"
            else:
                chosen = _apply_sentence_case(
                    substitutions.resolve_gender(male, female),
                    text,
                    match.start(),
                )
                rule_id = "wow_token_gender_neutral"
        elif match.group("name") is not None:
            chosen = _apply_sentence_case(substitutions.player_name, text, match.start())
            rule_id = "wow_token_player_name"
        elif match.group("cls") is not None:
            chosen = _apply_sentence_case(substitutions.player_class, text, match.start())
            rule_id = "wow_token_player_class"
        else:
            chosen = _apply_sentence_case(substitutions.player_race, text, match.start())
            rule_id = "wow_token_player_race"

        if record_logs:
            logs.append(
                {
                    "stage": 2,
                    "rule_id": rule_id,
                    "before": raw,
                    "after": chosen,
                }
            )
        return chosen

    resolved = _SUPPORTED_DYNAMIC_RE.sub(_replace, text)
    return resolved, logs


def resolve_dynamic_tokens(
    text: str,
    analysis: TokenAnalysis,
    *,
    policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
    neutral_substitutions: NeutralSubstitutions | None = None,
) -> DynamicResolutionResult:
    """Resolve dynamic WoW template tokens according to the configured DynamicVarPolicy."""
    if not isinstance(policy, DynamicVarPolicy):
        policy = DynamicVarPolicy(policy)
    subs = neutral_substitutions or NeutralSubstitutions()

    if not analysis.has_dynamic_vars:
        return DynamicResolutionResult(
            text=text,
            dynamic_var_status="none",
            variants={},
            variant_metadata={"policy": policy.value},
            transformations=(),
        )

    if policy == DynamicVarPolicy.OMIT_DYNAMIC:
        dynamic_raws = [tok.raw for tok in analysis.dynamic_tokens]
        log_entry = {
            "stage": 2,
            "rule_id": "dynamic_policy_omit",
            "before": ", ".join(dynamic_raws),
            "after": "excluded_dynamic",
        }
        return DynamicResolutionResult(
            text=text,
            dynamic_var_status="excluded_dynamic",
            variants={},
            variant_metadata={
                "policy": policy.value,
                "excluded": True,
                "dynamic_tokens": dynamic_raws,
            },
            transformations=(log_entry,),
        )

    # STRICT_NEUTRAL or VARIANT_EXPAND: compute neutral baseline first
    neutral_text, logs = _substitute_supported_dynamic(
        text,
        substitutions=subs,
        gender_branch=None,
        record_logs=True,
    )

    variants: dict[str, str] = {}
    variant_meta: dict[str, Any] = {
        "policy": policy.value,
        "fallback": "neutral",
    }

    if policy == DynamicVarPolicy.VARIANT_EXPAND and analysis.has_gender_conditional:
        male_text, _ = _substitute_supported_dynamic(
            text,
            substitutions=subs,
            gender_branch="male",
            record_logs=False,
        )
        female_text, _ = _substitute_supported_dynamic(
            text,
            substitutions=subs,
            gender_branch="female",
            record_logs=False,
        )
        variants = {
            "sex=male": male_text,
            "sex=female": female_text,
        }
        variant_meta = {
            "policy": policy.value,
            "fallback": "neutral",
            "variant_keys": ["sex=male", "sex=female"],
            "has_neutral_fallback": True,
        }
        logs.append(
            {
                "stage": 2,
                "rule_id": "dynamic_policy_variant_expand",
                "before": text,
                "after": neutral_text,
                "metadata": dict(variant_meta),
            }
        )

    if analysis.unsupported_tokens:
        for tok in analysis.unsupported_tokens:
            logs.append(
                {
                    "stage": 2,
                    "rule_id": "unsupported_dynamic_token",
                    "before": tok,
                    "after": tok,
                }
            )
        status = "unsupported_dynamic"
    elif variants:
        status = "variant_expanded"
    else:
        status = "resolved_neutral"

    return DynamicResolutionResult(
        text=neutral_text,
        dynamic_var_status=status,
        variants=variants,
        variant_metadata=variant_meta,
        transformations=tuple(logs),
    )


def strip_presentation_markup(text: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Strip WoW presentation-only markup (|T, |c...|r, |H...|h, $B, |n) while keeping text."""
    logs: list[dict[str, Any]] = []
    current = text

    # 1. Strip inline textures: |T...|t
    def _strip_texture(match: re.Match[str]) -> str:
        logs.append(
            {
                "stage": 3,
                "rule_id": "strip_texture",
                "before": match.group(0),
                "after": "",
            }
        )
        return ""

    current = _TEXTURE_RE.sub(_strip_texture, current)

    # 2. Strip color codes: |cAARRGGBB and |r (keep inner text intact)
    def _strip_color_start(match: re.Match[str]) -> str:
        logs.append(
            {
                "stage": 3,
                "rule_id": "strip_color_code",
                "before": match.group(0),
                "after": "",
            }
        )
        return ""

    def _strip_color_reset(match: re.Match[str]) -> str:
        logs.append(
            {
                "stage": 3,
                "rule_id": "strip_color_reset",
                "before": match.group(0),
                "after": "",
            }
        )
        return ""

    current = _COLOR_START_RE.sub(_strip_color_start, current)
    current = _COLOR_RESET_RE.sub(_strip_color_reset, current)

    # 3. Extract clean hyperlink labels: |H...|h[Label]|h -> Label
    def _strip_hyperlink(match: re.Match[str]) -> str:
        label = _clean_hyperlink_label(match.group(2))
        logs.append(
            {
                "stage": 3,
                "rule_id": "strip_hyperlink",
                "before": match.group(0),
                "after": label,
            }
        )
        return label

    current = _HYPERLINK_RE.sub(_strip_hyperlink, current)

    # 4. Line breaks: $B / $b / |n -> newline
    def _replace_break(match: re.Match[str]) -> str:
        logs.append(
            {
                "stage": 3,
                "rule_id": "normalize_line_break",
                "before": match.group(0),
                "after": "\n",
            }
        )
        return "\n"

    current = _DOLLAR_BREAK_RE.sub(_replace_break, current)
    current = _PIPE_NEWLINE_RE.sub(_replace_break, current)

    # 5. Escaped literal pipes: || -> |
    if "||" in current:
        before_pipe = current
        current = _ESCAPED_PIPE_RE.sub("|", current)
        if current != before_pipe:
            logs.append(
                {
                    "stage": 3,
                    "rule_id": "unescape_pipe",
                    "before": "||",
                    "after": "|",
                }
            )

    return current, tuple(logs)


__all__ = [
    "DEFAULT_GENDER_NEUTRAL_MAP",
    "DynamicResolutionResult",
    "NeutralSubstitutions",
    "ParsedToken",
    "TokenAnalysis",
    "analyze_tokens",
    "resolve_dynamic_tokens",
    "strip_presentation_markup",
]
