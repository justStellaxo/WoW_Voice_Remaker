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
# Branches can contain player variables. Nested gender expressions remain
# unsupported so a malformed opener cannot consume the next expression.
_GENDER_BRANCH = r"((?:[^:;$|\r\n]|\$(?![Gg]))+)"
_GENDER_COND_RE = re.compile(r"\$[Gg]" + _GENDER_BRANCH + ":" + _GENDER_BRANCH + ";")
_PLAYER_NAME_RE = re.compile(r"\$[Nn]")
_PLAYER_CLASS_RE = re.compile(r"\$[Cc]")
_PLAYER_RACE_RE = re.compile(r"\$[Rr]")
_DOLLAR_BREAK_RE = re.compile(r"\$[Bb]")

# "<name>" is a placeholder. Any other "<...>" tells what a speaker does or how it sounds.
_PLACEHOLDER = r"<(?:(?i:name|class|race|target|player\w*|npc\w*)|[A-Za-z][A-Za-z-]*[0-9_][\w-]*)>"
_DIRECTION_RE = re.compile(rf"(?!{_PLACEHOLDER})<([^<>]+)>")
_SOUND_RE = re.compile(
    r"\*(?i:hic|cough|sigh|sniff|snort|sob|gulp|gasp|burp|yawn|groan|whir|click|beep|buzz)\w*\*"
)
# "|5traveler" is shown as "a traveler" or "an elf"
_ARTICLE_RE = re.compile(r"\|5(?=(\w))")

# Unsupported / unknown dynamic variable placeholders
_FORMAT_FIELD_RE = re.compile(
    r"(?<!%)%(?:\d+\$)?[csdifuxX](?!\w)"
    r"|(?<!%)%\([A-Za-z_][A-Za-z0-9_]*\)[csdifuxX]"
)
_UNSUPPORTED_VAR_RE = re.compile(
    r"\$[Gg][A-Za-z0-9_:-]*;?"
    r"|\$\d*[A-Za-z]"
    r"|\{[A-Za-z_][A-Za-z0-9_-]{0,31}\}|" + _PLACEHOLDER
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
    # A literal pipe cannot introduce a texture, link, color or line break.
    for match in _ESCAPED_PIPE_RE.finditer(text):
        _mask_span(scan_buf, match.start(), match.end())

    # 1. Inline textures: |T...|t (mask entire span; interior is non-spoken asset metadata)
    for match in _TEXTURE_RE.finditer("".join(scan_buf)):
        tokens.append(
            ParsedToken(
                kind="texture",
                raw=text[match.start():match.end()],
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
        link_data = text[match.start(1):match.end(1)]
        raw_label = text[match.start(2):match.end(2)]
        clean_label = _clean_hyperlink_label(raw_label)
        tokens.append(
            ParsedToken(
                kind="hyperlink",
                raw=text[match.start():match.end()],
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
                raw=text[match.start():match.end()],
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
                raw=text[match.start():match.end()],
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
        if not match.group(1).strip() or not match.group(2).strip():
            continue
        has_gender = True
        tokens.append(
            ParsedToken(
                kind="gender_conditional",
                raw=text[match.start():match.end()],
                start=match.start(),
                end=match.end(),
                is_dynamic=True,
                is_supported=True,
                payload={
                    "male": text[match.start(1):match.end(1)],
                    "female": text[match.start(2):match.end(2)],
                },
            )
        )
        # Preserve both branches for the player-variable and unsupported-field scans.
        _mask_span(scan_buf, match.start(), match.start() + 2)

    # In a positional field such as %1$c the dollar is part of the format string.
    for match in _FORMAT_FIELD_RE.finditer("".join(scan_buf)):
        tokens.append(ParsedToken(
            kind="unsupported_var", raw=match.group(0), start=match.start(), end=match.end(),
            is_dynamic=True, is_supported=False,
        ))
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
                    raw=text[match.start():match.end()],
                    start=match.start(),
                    end=match.end(),
                    is_dynamic=is_dynamic,
                    is_supported=True,
                )
            )
            _mask_span(scan_buf, match.start(), match.end())

    # 6. Unsupported / unknown dynamic variables remaining in scan buffer
    buf_str = "".join(scan_buf)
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
    tokens.sort(key=lambda tok: (tok.start, tok.end, tok.kind))
    has_dynamic = any(tok.is_dynamic for tok in tokens)

    return TokenAnalysis(
        found_tokens=tuple(tokens),
        unsupported_tokens=tuple(dict.fromkeys(tok.raw for tok in tokens if not tok.is_supported)),
        has_dynamic_vars=has_dynamic,
        has_gender_conditional=has_gender,
    )


def uses_english_rules(locale: str) -> bool:
    """Recognize English client locales such as enUS, enGB and en-GB."""
    return re.fullmatch(r"en(?:[-_]?[a-z]{2})?", locale.strip().lower()) is not None


def unresolved_spoken_fields(*scripts: str) -> tuple[str, ...]:
    """Find placeholders left in final speech, where no later replacement will run."""
    return tuple(dict.fromkeys(
        token.raw
        for script in scripts
        if any(marker in script for marker in "$%<{")
        for token in analyze_tokens(script).dynamic_tokens
    ))


def _substitute_supported_dynamic(
    text: str,
    analysis: TokenAnalysis,
    *,
    substitutions: NeutralSubstitutions | None,
    gender_branch: str | None = None,
    record_logs: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Apply the visible source spans identified in Stage 1, including branch contents."""
    logs: list[dict[str, Any]] = []
    edits: list[tuple[int, int, str, str]] = []
    for token in analysis.dynamic_tokens:
        if not token.is_supported:
            continue
        start, end = token.start, token.end
        if token.kind == "gender_conditional":
            male, female = token.payload["male"], token.payload["female"]
            if gender_branch is not None:
                # Delete the delimiters and the unused branch. Player tokens in
                # the retained branch keep their original source offsets.
                if gender_branch == "male":
                    left, right = start + 2, start + 2 + len(male)
                else:
                    left, right = end - 1 - len(female), end - 1
                edits.extend(((start, left, "", ""), (right, end, "", "")))
                continue
            if substitutions is None:
                continue
            word = substitutions.resolve_gender(
                strip_presentation_markup(male)[0], strip_presentation_markup(female)[0]
            )
            rule = "wow_token_gender_neutral"
        else:
            if substitutions is None:
                continue
            word = getattr(substitutions, token.kind)
            rule = "wow_token_" + token.kind
        edits.append((start, end, _apply_sentence_case(word, text, start), rule))

    parts: list[str] = []
    cursor = 0
    for start, end, replacement, rule in sorted(edits):
        if start < cursor:
            continue  # Covered by a neutral replacement or discarded branch.
        parts.extend((text[cursor:start], replacement))
        cursor = end
        if record_logs and rule:
            logs.append({
                "stage": 2, "rule_id": rule,
                "before": text[start:end], "after": replacement,
            })
    parts.append(text[cursor:])
    return "".join(parts), logs


def resolve_dynamic_tokens(
    text: str,
    analysis: TokenAnalysis,
    *,
    policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
    neutral_substitutions: NeutralSubstitutions | None = None,
    locale: str = "enUS",
) -> DynamicResolutionResult:
    """Resolve dynamic WoW template tokens according to the configured DynamicVarPolicy."""
    if not isinstance(policy, DynamicVarPolicy):
        policy = DynamicVarPolicy(policy)
    subs = neutral_substitutions
    if subs is None and uses_english_rules(locale):
        subs = NeutralSubstitutions()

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
        text, analysis,
        substitutions=subs,
        gender_branch=None,
        record_logs=True,
    )

    variants: dict[str, str] = {}
    variant_meta: dict[str, Any] = {"policy": policy.value}
    if subs is not None:
        variant_meta["fallback"] = "neutral"
    else:
        logs.append({"stage": 2, "rule_id": "missing_neutral_substitutions", "locale": locale})

    if policy == DynamicVarPolicy.VARIANT_EXPAND and analysis.has_gender_conditional:
        male_text, _ = _substitute_supported_dynamic(
            text, analysis,
            substitutions=subs,
            gender_branch="male",
            record_logs=False,
        )
        female_text, _ = _substitute_supported_dynamic(
            text, analysis,
            substitutions=subs,
            gender_branch="female",
            record_logs=False,
        )
        variants = {
            "sex=male": male_text,
            "sex=female": female_text,
        }
        variant_meta.update({
            "variant_keys": ["sex=male", "sex=female"],
            "has_neutral_fallback": subs is not None,
        })
        logs.append(
            {
                "stage": 2,
                "rule_id": "dynamic_policy_variant_expand",
                "before": text,
                "after": neutral_text,
                "metadata": dict(variant_meta),
            }
        )

    if analysis.unsupported_tokens or subs is None:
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


def is_stage_direction(source_text: str) -> bool:
    """Tell whether a line only describes a scene, such as "<The page is blank.>"."""
    rest = _DIRECTION_RE.sub(" ", source_text)
    return rest != source_text and not any(
        ch.isalnum() for ch in strip_presentation_markup(rest)[0]
    )


def drop_stage_directions(text: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Leave out what a speaker does. A line with nothing else keeps the description."""
    spoken = _SOUND_RE.sub(" ", _DIRECTION_RE.sub(" ", text))
    if not any(ch.isalnum() for ch in spoken):
        spoken = _DIRECTION_RE.sub(r"\1", text)
    spoken = spoken.replace("*", "")
    if spoken == text:
        return text, ()
    return spoken, ({
        "stage": 3, "rule_id": "drop_stage_direction", "before": text, "after": spoken,
    },)


def strip_presentation_markup(text: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Strip WoW presentation-only markup (|T, |c...|r, |H...|h, $B, |n) while keeping text."""
    logs: list[dict[str, Any]] = []
    # Protect escaped pipes before any markup regex can consume the second pipe.
    escaped_pipe = "\ue000"
    while escaped_pipe in text:
        escaped_pipe += "\ue001"
    current = text.replace("||", escaped_pipe)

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

    current = _ARTICLE_RE.sub(
        lambda m: "an " if m.group(1).lower() in "aeiou" else "a ", current
    )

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
    if escaped_pipe in current:
        current = current.replace(escaped_pipe, "|")
        logs.append({"stage": 3, "rule_id": "unescape_pipe", "before": "||", "after": "|"})

    return current, tuple(logs)


__all__ = [
    "DEFAULT_GENDER_NEUTRAL_MAP",
    "DynamicResolutionResult",
    "NeutralSubstitutions",
    "ParsedToken",
    "TokenAnalysis",
    "analyze_tokens",
    "drop_stage_directions",
    "is_stage_direction",
    "resolve_dynamic_tokens",
    "strip_presentation_markup",
]
