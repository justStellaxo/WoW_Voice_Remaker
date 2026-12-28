"""Safe, bounded pure-Python recursive-descent Lua table literal parser.

Strictly data-only: parses Lua table literals, primitive literals, comments,
and top-level variable assignments without ever executing code (`exec`/`eval`).
Designed for untrusted QuestieDB supplements and WoW SavedVariables files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import RemakerError, sha256_bytes

_LUA_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "and",
        "break",
        "do",
        "else",
        "elseif",
        "end",
        "false",
        "for",
        "function",
        "goto",
        "if",
        "in",
        "local",
        "nil",
        "not",
        "or",
        "repeat",
        "return",
        "then",
        "true",
        "until",
        "while",
    }
)

_SIMPLE_ESCAPES: dict[str, str] = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    '"': '"',
    "'": "'",
}


class LuaParseError(RemakerError):
    """Raised when Lua input is malformed, contains executable syntax, or exceeds safety limits."""

    def __init__(
        self,
        message: str,
        *,
        line: int | None = None,
        column: int | None = None,
    ) -> None:
        loc = f" (line {line}, col {column})" if line is not None and column is not None else ""
        super().__init__(f"Lua parse error{loc}: {message}")
        self.line = line
        self.column = column


@dataclass(frozen=True, slots=True)
class LuaParserLimits:
    """Resource safety limits enforced during tokenization and parsing."""

    max_bytes: int = 16 * 1024 * 1024
    max_tokens: int = 500_000
    max_depth: int = 32
    max_table_entries: int = 200_000

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be > 0")
        if self.max_table_entries <= 0:
            raise ValueError("max_table_entries must be > 0")


DEFAULT_LUA_LIMITS = LuaParserLimits()


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # IDENT, STRING, NUMBER, BOOL, NIL, PUNCT, EOF
    value: Any
    line: int
    column: int


class _LuaTokenizer:
    """Bounded tokenizer for the Lua data-literal subset."""

    def __init__(self, source: str, limits: LuaParserLimits) -> None:
        self._src = source
        self._len = len(source)
        self._limits = limits
        self._pos = 0
        self._line = 1
        self._col = 1

    def _peek(self, offset: int = 0) -> str:
        idx = self._pos + offset
        if 0 <= idx < self._len:
            return self._src[idx]
        return ""

    def _advance(self, count: int = 1) -> str:
        out_parts: list[str] = []
        for _ in range(count):
            if self._pos >= self._len:
                break
            ch = self._src[self._pos]
            self._pos += 1
            if ch == "\n":
                self._line += 1
                self._col = 1
            else:
                self._col += 1
            out_parts.append(ch)
        return "".join(out_parts)

    def _match_long_bracket_open(self) -> int | None:
        """If positioned at `[=*[`, return the count of `=` characters, else None."""
        if self._peek(0) != "[":
            return None
        offset = 1
        while self._peek(offset) == "=":
            offset += 1
        if self._peek(offset) == "[":
            return offset - 1
        return None

    def _read_long_bracket_body(self, eq_count: int, start_line: int, start_col: int) -> str:
        # Consume opening `[` + `=`*eq_count + `[`
        self._advance(eq_count + 2)
        # Lua strips an immediate first newline inside long brackets.
        if self._peek() == "\r" and self._peek(1) == "\n":
            self._advance(2)
        elif self._peek() == "\n":
            self._advance(1)

        closing = "]" + ("=" * eq_count) + "]"
        close_idx = self._src.find(closing, self._pos)
        if close_idx == -1:
            raise LuaParseError(
                "Unterminated long bracket string or comment",
                line=start_line,
                column=start_col,
            )
        body = self._src[self._pos : close_idx]
        # Update line/column accurately over consumed body + closing delimiter
        segment = self._src[self._pos : close_idx + len(closing)]
        newlines = segment.count("\n")
        if newlines:
            self._line += newlines
            self._col = len(segment) - segment.rfind("\n")
        else:
            self._col += len(segment)
        self._pos = close_idx + len(closing)
        return body

    def _skip_whitespace_and_comments(self) -> None:
        while self._pos < self._len:
            ch = self._peek()
            if ch in " \t\r\n\f\v":
                self._advance()
                continue
            if ch == "-" and self._peek(1) == "-":
                comment_line, comment_col = self._line, self._col
                self._advance(2)
                eq_count = self._match_long_bracket_open()
                if eq_count is not None:
                    self._read_long_bracket_body(eq_count, comment_line, comment_col)
                else:
                    while self._pos < self._len and self._peek() != "\n":
                        self._advance()
                continue
            break

    def _read_quoted_string(self) -> _Token:
        start_line, start_col = self._line, self._col
        quote = self._advance()
        # Decimal and hexadecimal escapes encode individual bytes. Adjacent
        # escapes can form a single UTF-8 character.
        chars = bytearray()

        while self._pos < self._len:
            ch = self._advance()
            if ch == quote:
                try:
                    value = chars.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise LuaParseError(
                        "String escapes do not form valid UTF-8", line=start_line, column=start_col
                    ) from exc
                return _Token("STRING", value, start_line, start_col)
            if ch in ("\n", "\r"):
                raise LuaParseError(
                    "Unescaped newline in quoted string",
                    line=start_line,
                    column=start_col,
                )
            if ch != "\\":
                chars.extend(ch.encode("utf-8"))
                continue

            if self._pos >= self._len:
                raise LuaParseError(
                    "Unterminated escape sequence in string",
                    line=start_line,
                    column=start_col,
                )

            esc = self._advance()
            if esc in _SIMPLE_ESCAPES:
                chars.extend(_SIMPLE_ESCAPES[esc].encode("ascii"))
            elif esc == "\n":
                chars.extend(b"\n")
            elif esc == "\r":
                if self._peek() == "\n":
                    self._advance()
                chars.extend(b"\n")
            elif esc == "z":
                while self._pos < self._len and self._peek() in " \t\r\n\f\v":
                    self._advance()
            elif esc == "x":
                h1, h2 = self._peek(0), self._peek(1)
                if (
                    len(h1) == 1
                    and len(h2) == 1
                    and all(c in "0123456789abcdefABCDEF" for c in (h1, h2))
                ):
                    self._advance(2)
                    chars.append(int(h1 + h2, 16))
                else:
                    raise LuaParseError(
                        "Invalid hexadecimal escape sequence",
                        line=self._line,
                        column=self._col,
                    )
            elif esc == "u":
                if self._peek() != "{":
                    raise LuaParseError(
                        "Expected '{' after \\u escape",
                        line=self._line,
                        column=self._col,
                    )
                self._advance()
                codepoint = 0
                digit_start = self._pos
                while self._pos < self._len and self._peek() != "}":
                    d = self._advance()
                    if d not in "0123456789abcdefABCDEF":
                        raise LuaParseError(
                            f"Invalid character {d!r} in \\u{{...}} escape",
                            line=self._line,
                            column=self._col,
                        )
                    codepoint = codepoint * 16 + int(d, 16)
                    if codepoint > 0x10FFFF:
                        raise LuaParseError(
                            "Unicode escape out of range", line=self._line, column=self._col
                        )
                if self._peek() != "}" or self._pos == digit_start:
                    raise LuaParseError(
                        "Unterminated or empty \\u{...} escape",
                        line=self._line,
                        column=self._col,
                    )
                self._advance()
                if 0xD800 <= codepoint <= 0xDFFF:
                    raise LuaParseError(
                        "Unicode escape cannot encode a surrogate",
                        line=self._line,
                        column=self._col,
                    )
                chars.extend(chr(codepoint).encode("utf-8"))
            elif "0" <= esc <= "9":
                digits = [esc]
                for _ in range(2):
                    if "0" <= self._peek() <= "9":
                        digits.append(self._advance())
                    else:
                        break
                byte_val = int("".join(digits), 10)
                if byte_val > 255:
                    raise LuaParseError(
                        f"Decimal escape out of byte range: \\{''.join(digits)}",
                        line=self._line,
                        column=self._col,
                    )
                chars.append(byte_val)
            else:
                raise LuaParseError(
                    f"Unsupported escape sequence '\\{esc}'",
                    line=self._line,
                    column=self._col,
                )

        raise LuaParseError(
            "Unterminated quoted string",
            line=start_line,
            column=start_col,
        )

    def _read_number(self) -> _Token:
        start_line, start_col = self._line, self._col
        start_pos = self._pos

        if self._peek() == "0" and self._peek(1) in ("x", "X"):
            self._advance(2)
            hex_start = self._pos
            while self._pos < self._len and self._peek() in "0123456789abcdefABCDEF":
                self._advance()
            if self._pos == hex_start:
                raise LuaParseError(
                    "Malformed hexadecimal number literal",
                    line=start_line,
                    column=start_col,
                )
            raw = self._src[hex_start : self._pos]
            return self._number_token(raw, start_line, start_col, base=16)

        is_float = False
        while self._peek().isdigit():
            self._advance()
        if self._peek() == ".":
            is_float = True
            self._advance()
            while self._peek().isdigit():
                self._advance()
        if self._peek() in ("e", "E"):
            is_float = True
            self._advance()
            if self._peek() in ("+", "-"):
                self._advance()
            exp_start = self._pos
            while self._peek().isdigit():
                self._advance()
            if self._pos == exp_start:
                raise LuaParseError(
                    "Malformed numeric exponent",
                    line=start_line,
                    column=start_col,
                )

        raw = self._src[start_pos : self._pos]
        if self._peek().isalpha() or self._peek() == "_":
            raise LuaParseError(
                f"Malformed numeric literal near {raw!r}",
                line=start_line,
                column=start_col,
            )
        return self._number_token(raw, start_line, start_col, base=None if is_float else 10)

    @staticmethod
    def _number_token(raw: str, line: int, column: int, *, base: int | None) -> _Token:
        try:
            value = float(raw) if base is None else int(raw, base)
            if not math.isfinite(value):
                raise ValueError("nonfinite")
        except (ValueError, OverflowError) as exc:
            raise LuaParseError(
                "Invalid or out-of-range number literal", line=line, column=column,
            ) from exc
        return _Token("NUMBER", value, line, column)

    def _read_ident(self) -> _Token:
        start_line, start_col = self._line, self._col
        start_pos = self._pos
        self._advance()
        while self._pos < self._len and (self._peek().isalnum() or self._peek() == "_"):
            self._advance()
        word = self._src[start_pos : self._pos]
        if word == "true":
            return _Token("BOOL", True, start_line, start_col)
        if word == "false":
            return _Token("BOOL", False, start_line, start_col)
        if word == "nil":
            return _Token("NIL", None, start_line, start_col)
        return _Token("IDENT", word, start_line, start_col)

    def tokenize(self) -> list[_Token]:
        tokens: list[_Token] = []
        max_tokens = self._limits.max_tokens

        while True:
            self._skip_whitespace_and_comments()
            if self._pos >= self._len:
                tokens.append(_Token("EOF", None, self._line, self._col))
                return tokens

            if len(tokens) >= max_tokens:
                raise LuaParseError(
                    f"Lua token count exceeded safety limit ({max_tokens})",
                    line=self._line,
                    column=self._col,
                )

            ch = self._peek()
            start_line, start_col = self._line, self._col

            if ch in ('"', "'"):
                tokens.append(self._read_quoted_string())
            elif ch == "[":
                eq_count = self._match_long_bracket_open()
                if eq_count is not None:
                    text = self._read_long_bracket_body(eq_count, start_line, start_col)
                    tokens.append(_Token("STRING", text, start_line, start_col))
                else:
                    self._advance()
                    tokens.append(_Token("PUNCT", "[", start_line, start_col))
            elif ch in "{}]=,;+-":
                self._advance()
                tokens.append(_Token("PUNCT", ch, start_line, start_col))
            elif ch.isdigit() or (ch == "." and self._peek(1).isdigit()):
                tokens.append(self._read_number())
            elif ch.isalpha() or ch == "_":
                tokens.append(self._read_ident())
            else:
                raise LuaParseError(
                    f"Unexpected character {ch!r} in Lua data literal",
                    line=start_line,
                    column=start_col,
                )


class _LuaParser:
    """Bounded recursive-descent parser for Lua table literals and assignments."""

    def __init__(self, tokens: list[_Token], limits: LuaParserLimits) -> None:
        self._tokens = tokens
        self._limits = limits
        self._idx = 0
        self._depth = 0
        self._table_entries = 0

    def _current(self) -> _Token:
        return self._tokens[self._idx]

    def _peek(self, offset: int = 1) -> _Token:
        target = self._idx + offset
        if 0 <= target < len(self._tokens):
            return self._tokens[target]
        return self._tokens[-1]

    def _consume(self, kind: str | None = None, value: Any = None) -> _Token:
        tok = self._current()
        if kind is not None and tok.kind != kind:
            raise LuaParseError(
                f"Expected {kind}, got {tok.kind} ({tok.value!r})",
                line=tok.line,
                column=tok.column,
            )
        if value is not None and tok.value != value:
            raise LuaParseError(
                f"Expected {value!r}, got {tok.value!r}",
                line=tok.line,
                column=tok.column,
            )
        self._idx += 1
        return tok

    def parse_single_value(self) -> Any:
        val = self._parse_value()
        eof = self._current()
        if eof.kind != "EOF":
            raise LuaParseError(
                f"Unexpected trailing token {eof.value!r}",
                line=eof.line,
                column=eof.column,
            )
        return val

    def parse_assignments(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        while self._current().kind != "EOF":
            tok = self._current()
            if tok.kind == "PUNCT" and tok.value == ";":
                self._consume()
                continue

            if tok.kind == "IDENT" and tok.value == "return":
                self._consume()
                result["__return__"] = self._parse_value()
                while self._current().kind == "PUNCT" and self._current().value == ";":
                    self._consume()
                if self._current().kind != "EOF":
                    extra = self._current()
                    raise LuaParseError(
                        f"Unexpected token {extra.value!r} after top-level return",
                        line=extra.line,
                        column=extra.column,
                    )
                break

            if tok.kind == "IDENT" and tok.value == "local":
                self._consume()
                tok = self._current()

            if tok.kind != "IDENT":
                raise LuaParseError(
                    f"Expected top-level variable identifier, got {tok.kind} ({tok.value!r})",
                    line=tok.line,
                    column=tok.column,
                )
            if tok.value in _LUA_RESERVED_KEYWORDS:
                raise LuaParseError(
                    f"Unsupported Lua keyword {tok.value!r} in data-only parser",
                    line=tok.line,
                    column=tok.column,
                )

            var_name = str(self._consume("IDENT").value)
            self._consume("PUNCT", "=")
            result[var_name] = self._parse_value()

            while self._current().kind == "PUNCT" and self._current().value == ";":
                self._consume()

        return result

    def _parse_value(self) -> Any:
        tok = self._current()
        if tok.kind == "STRING":
            self._consume()
            return tok.value
        if tok.kind == "NUMBER":
            self._consume()
            return tok.value
        if tok.kind == "BOOL":
            self._consume()
            return tok.value
        if tok.kind == "NIL":
            self._consume()
            return None
        if tok.kind == "PUNCT" and tok.value in ("-", "+"):
            sign = self._consume().value
            num_tok = self._consume("NUMBER")
            return -num_tok.value if sign == "-" else +num_tok.value
        if tok.kind == "PUNCT" and tok.value == "{":
            return self._parse_table()

        raise LuaParseError(
            f"Unsupported or invalid Lua literal token {tok.kind} ({tok.value!r})",
            line=tok.line,
            column=tok.column,
        )

    def _parse_table_key(self) -> int | float | str | bool:
        tok = self._current()
        if tok.kind == "STRING":
            self._consume()
            return str(tok.value)
        if tok.kind == "NUMBER":
            self._consume()
            return tok.value
        if tok.kind == "BOOL":
            self._consume()
            return bool(tok.value)
        if tok.kind == "PUNCT" and tok.value in ("-", "+"):
            sign = self._consume().value
            num_tok = self._consume("NUMBER")
            return -num_tok.value if sign == "-" else +num_tok.value
        raise LuaParseError(
            f"Invalid Lua table key {tok.kind} ({tok.value!r})",
            line=tok.line,
            column=tok.column,
        )

    def _parse_table(self) -> dict[Any, Any] | list[Any]:
        open_tok = self._consume("PUNCT", "{")
        self._depth += 1
        if self._depth > self._limits.max_depth:
            raise LuaParseError(
                f"Lua table nesting depth exceeded safety limit ({self._limits.max_depth})",
                line=open_tok.line,
                column=open_tok.column,
            )

        try:
            entries: dict[Any, Any] = {}
            boolean_entries: dict[bool, Any] = {}
            has_explicit_key = False
            next_array_index = 1

            while True:
                tok = self._current()
                if tok.kind == "PUNCT" and tok.value == "}":
                    self._consume()
                    break
                if tok.kind == "EOF":
                    raise LuaParseError(
                        "Unterminated Lua table (missing '}')",
                        line=open_tok.line,
                        column=open_tok.column,
                    )

                self._table_entries += 1
                if self._table_entries > self._limits.max_table_entries:
                    raise LuaParseError(
                        "Lua table entry count exceeded safety limit "
                        f"({self._limits.max_table_entries})",
                        line=tok.line,
                        column=tok.column,
                    )

                if tok.kind == "PUNCT" and tok.value == "[":
                    has_explicit_key = True
                    self._consume("PUNCT", "[")
                    key = self._parse_table_key()
                    self._consume("PUNCT", "]")
                    self._consume("PUNCT", "=")
                elif (
                    tok.kind == "IDENT"
                    and self._peek(1).kind == "PUNCT"
                    and self._peek(1).value == "="
                ):
                    if tok.value in _LUA_RESERVED_KEYWORDS:
                        raise LuaParseError(
                            f"Reserved Lua keyword {tok.value!r} cannot be used as bare table key",
                            line=tok.line,
                            column=tok.column,
                        )
                    has_explicit_key = True
                    key = str(self._consume("IDENT").value)
                    self._consume("PUNCT", "=")
                else:
                    key = next_array_index
                    next_array_index += 1

                val = self._parse_value()
                target = boolean_entries if isinstance(key, bool) else entries
                if val is None:
                    target.pop(key, None)
                else:
                    target[key] = val

                sep = self._current()
                if sep.kind == "PUNCT" and sep.value in (",", ";"):
                    self._consume()
                elif sep.kind == "PUNCT" and sep.value == "}":
                    continue
                else:
                    raise LuaParseError(
                        f"Expected ',', ';', or '}}' in Lua table, got {sep.kind} ({sep.value!r})",
                        line=sep.line,
                        column=sep.column,
                    )

            if not has_explicit_key:
                if next_array_index == 1:
                    return {}
                return [entries.get(i) for i in range(1, next_array_index)]
            # Lua distinguishes true from 1 and false from 0. Python dicts
            # cannot represent both at once. Never silently drop a field.
            if any(key in entries for key in boolean_entries):
                raise LuaParseError(
                    "Cannot combine equivalent boolean and numeric keys",
                    line=open_tok.line, column=open_tok.column,
                )
            entries.update(boolean_entries)
            return entries
        finally:
            self._depth -= 1


def _prepare_source(text: str, limits: LuaParserLimits) -> str:
    try:
        byte_len = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise LuaParseError("Lua input is not valid UTF-8") from exc
    if byte_len > limits.max_bytes:
        raise LuaParseError(
            f"Lua input size ({byte_len} bytes) exceeds safety limit ({limits.max_bytes} bytes)"
        )
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def parse_lua_value(
    text: str,
    *,
    limits: LuaParserLimits | None = None,
) -> Any:
    """Parse a single Lua literal value (table, string, number, bool, or nil)."""
    active_limits = limits or DEFAULT_LUA_LIMITS
    clean = _prepare_source(text, active_limits)
    tokens = _LuaTokenizer(clean, active_limits).tokenize()
    return _LuaParser(tokens, active_limits).parse_single_value()


def parse_lua_assignments(
    text: str,
    *,
    limits: LuaParserLimits | None = None,
) -> dict[str, Any]:
    """Parse top-level Lua variable assignments (e.g. SavedVariables) into a dict."""
    active_limits = limits or DEFAULT_LUA_LIMITS
    clean = _prepare_source(text, active_limits)
    tokens = _LuaTokenizer(clean, active_limits).tokenize()
    return _LuaParser(tokens, active_limits).parse_assignments()


def parse_lua_file(
    path: Path | str,
    *,
    limits: LuaParserLimits | None = None,
) -> dict[str, Any]:
    """Read a local Lua data file within byte limits and parse top-level assignments."""
    data, _ = parse_lua_snapshot(path, limits=limits)
    return data


def parse_lua_snapshot(
    path: Path | str, *, limits: LuaParserLimits | None = None,
) -> tuple[dict[str, Any], str]:
    """Return parsed data and the digest of the same bounded input bytes."""
    active_limits = limits or DEFAULT_LUA_LIMITS
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Lua file not found: {file_path}")
    file_size = file_path.stat().st_size
    if file_size > active_limits.max_bytes:
        raise LuaParseError(
            f"Lua file size ({file_size} bytes) exceeds safety limit "
            f"({active_limits.max_bytes} bytes)"
        )
    with file_path.open("rb") as stream:
        raw = stream.read(active_limits.max_bytes + 1)
    if len(raw) > active_limits.max_bytes:
        raise LuaParseError("Lua file grew beyond the byte limit during import")
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LuaParseError(f"Lua file is not valid UTF-8: {exc}") from exc
    return parse_lua_assignments(content, limits=active_limits), sha256_bytes(raw)


def lua_json_value(value: Any) -> Any:
    """Convert Lua metadata to sortable JSON after the adapter has read typed keys."""
    if isinstance(value, list):
        return [lua_json_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    names = [str(key).lower() if isinstance(key, bool) else str(key) for key in value]
    if len(set(names)) != len(names):
        # Keep both the numeric and string forms of a key in raw metadata.
        return {"__lua_entries__": [[k, lua_json_value(v)] for k, v in value.items()]}
    return {k: lua_json_value(v) for k, v in zip(names, value.values(), strict=True)}


def lua_table_values(table: Any) -> list[Any]:
    """Iterate a parsed Lua list or integer-keyed table in deterministic order."""
    if isinstance(table, list):
        return list(table)
    if isinstance(table, dict):
        if all(isinstance(k, int) and not isinstance(k, bool) for k in table):
            return [table[k] for k in sorted(table)]
        return [table[k] for k in sorted(table, key=lambda item: str(item))]
    return []


__all__ = [
    "DEFAULT_LUA_LIMITS",
    "LuaParseError",
    "LuaParserLimits",
    "lua_table_values",
    "parse_lua_assignments",
    "parse_lua_file",
    "parse_lua_value",
]
